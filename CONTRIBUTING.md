# Contributing to einheit

## This is a mirror

`einheit-solver/einheit` — the repository you are reading this in — is a **public mirror** of a
private development repository, kept in sync with [copybara](https://github.com/google/copybara).
Development happens in the private repo; this mirror receives its exports.

That has one consequence worth knowing before you open a pull request: **an inbound PR here is
imported back into the private repo, reviewed and merged there, and then re-exported to this
mirror as a new commit.** Your change lands, but under a different commit hash than the one you
pushed — the import is a `CHANGE_REQUEST`, not a fast-forward. If you watch this repo for merges of
your own PR and don't see one, check whether an equivalent commit landed instead; that is the
expected path, not a sign your contribution was dropped.

Everything that ships here — the solver crates, the CLI, the Python bindings, the docs site, the
tests, the CI — is real and is what actually gets reviewed and merged. The mirror only changes
*where* the review and merge happen, not what is reviewed.

## What real CI gates on

The CI defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on this public repo,
on hosted GitHub runners, and covers what a filtered public checkout can run standalone: formatting,
clippy, the test suite, the gated-feature build, `cargo deny`, and the Python bindings' lint/type
checks. **The private repo runs a fuller pipeline** — the same jobs plus internal tooling and the
performance-benchmark gates this repo does not carry — and that is the real gate a change has to
clear before anything ships. Green CI here is necessary, not sufficient; treat the public checks as
"clean enough to review," not "clean enough to merge as-is."

## Building and testing

You need a recent Rust toolchain (see [`rust-toolchain.toml`](rust-toolchain.toml) for the pinned
version) and [`just`](https://github.com/casey/just):

```sh
git clone https://github.com/einheit-solver/einheit
cd einheit
just rust-build       # build the workspace
just rust-testing      # tests + doctests
just code-hygiene      # the full local pipeline: fmt, clippy, tests, gated-features, deny, py hygiene
```

Run `just --list` for every recipe. Individual pieces of `code-hygiene` are also their own recipes
(`rust-formatting`, `rust-linting`, `rust-dependencies`, …), named to match the CI job they mirror.

The Python bindings (`crates/einheit-py`) use [uv](https://docs.astral.sh/uv/):

```sh
just python-build   # editable install into the uv dev env
just python-test    # build + run pytest
```

The docs site (`docs/`) is a separate Node/pnpm project — see [`docs/README.md`](docs/README.md).

### Fonts

The docs site's brand typeface, Satoshi, is not in this repository, and the build renders correctly
without it (a fallback sans-serif stack). This is deliberate, not an oversight: Satoshi is licensed
under the [ITF Free Font License (FFL) 2.0](https://www.fontshare.com/fonts/satoshi), which
explicitly permits self-hosting a font you obtained yourself (§01, e.g. via CSS `@font-face`) but
forbids redistributing the font file itself "through another font website, font library,
marketplace, repository, download service, … or any other means" (§02). Committing the file into a
public GitHub repository is exactly the distribution channel that clause rules out, so it stays in
the private development repo and is excluded from this mirror.

This is not a workaround — the license explicitly contemplates each user obtaining their own copy:

> Any third party wishing to use the Font Software must obtain their own copy directly from
> Fontshare and be independently bound by this License.

If you want the real brand face while working on the docs site:

1. Download `Satoshi-Variable.woff2` from <https://www.fontshare.com/fonts/satoshi>.
2. Place it at `docs/src/fonts/Satoshi-Variable.woff2`.
3. Build as usual.

**Do not commit it.** The path is in [`.gitignore`](.gitignore) for exactly this reason — a commit
would redistribute the font from this repository on your behalf, breaching the license. See
[`docs/src/fonts/README.md`](docs/src/fonts/README.md) for the same instructions in place.

## Before you open a PR

- Run `just code-hygiene` and fix anything red. It is exactly what CI runs.
- Keep the change focused — one coherent fix or feature per PR is easier to import cleanly.
- If you're fixing a bug, add a test that fails without your fix. A regression that isn't pinned by
  a test can come back.
- Write a clear PR description: what changed and why. It becomes the commit message (or close to
  it) on both sides of the mirror.

## Reporting issues

Open a GitHub issue on this repo. Include the model or a minimal reproduction where you can — a
solver bug report without an instance to reproduce it against is hard to act on.

## License

By contributing, you agree that your contribution is licensed under the [MIT License](LICENSE), the
same license as the rest of the project.
