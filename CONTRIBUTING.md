# Contributing to einheit

Contributions are welcome. This page is what you need to build the project, test a change, and open
a pull request that is easy to review.

## Building and testing

You need a recent Rust toolchain (see [`rust-toolchain.toml`](rust-toolchain.toml) for the pinned
version) and [`just`](https://github.com/casey/just):

```sh
git clone https://github.com/einheit-solver/einheit
cd einheit
just rust-build        # build the workspace
just rust-testing      # tests + doctests
just code-hygiene      # the full local pipeline: fmt, clippy, tests, gated-features, deny, py hygiene
```

`just code-hygiene` is exactly what CI runs, so a green run locally means a green run there. Use
`just --list` for every recipe; the individual pieces are their own recipes too
(`rust-formatting`, `rust-linting`, `rust-dependencies`, …), each named after the CI job it matches.

The Python bindings (`crates/einheit-py`) use [uv](https://docs.astral.sh/uv/):

```sh
just python-build   # editable install into the uv dev env
just python-test    # build + run pytest
```

The docs site (`docs/`) is a separate Node/pnpm project — see [`docs/README.md`](docs/README.md).

### Fonts

The docs site's brand typeface, Satoshi, is not in this repository, and the build renders correctly
without it (a fallback sans-serif stack). That is deliberate, not an oversight: Satoshi is licensed
under the [ITF Free Font License (FFL) 2.0](https://www.fontshare.com/fonts/satoshi), which
explicitly permits self-hosting a font you obtained yourself (§01, e.g. via CSS `@font-face`) but
forbids redistributing the font file itself "through another font website, font library,
marketplace, repository, download service, … or any other means" (§02). Committing the file into a
public repository is exactly the distribution channel that clause rules out.

This is not a workaround — the licence explicitly contemplates each user obtaining their own copy:

> Any third party wishing to use the Font Software must obtain their own copy directly from
> Fontshare and be independently bound by this License.

If you want the real brand face while working on the docs site:

1. Download `Satoshi-Variable.woff2` from <https://www.fontshare.com/fonts/satoshi>.
2. Place it at `docs/src/fonts/Satoshi-Variable.woff2`.
3. Build as usual.

**Do not commit it.** The path is in [`.gitignore`](.gitignore) for exactly this reason — a commit
would redistribute the font from this repository on your behalf, breaching the licence. See
[`docs/src/fonts/README.md`](docs/src/fonts/README.md) for the same instructions in place.

## Before you open a PR

- Run `just code-hygiene` and fix anything red. It is exactly what CI runs.
- Keep the change focused. One coherent fix or feature per PR reviews far better than a batch.
- If you are fixing a bug, add a test that fails without your fix. A regression that is not pinned
  by a test can come back.
- If a user can observe the change, add a release-notes fragment: run `uvx scriv create` and fill
  in the file it creates in `changelog.d/`. [`changelog.d/README.md`](changelog.d/README.md)
  explains the categories. A change a user cannot observe, such as a refactor or a test, needs no
  fragment; say so with a `Changelog: none` line in a commit message.
- Write a clear description: what changed and why. It becomes the commit message, or close to it.

A merged contribution may land as an equivalent commit rather than as a fast-forward of your
branch. Your authorship is preserved either way — so if you do not see your own commit hash on
`main`, look for the change itself before assuming it was dropped.

## Reporting issues

Open a GitHub issue on this repository. Include the model or a minimal reproduction where you can —
a solver bug report without an instance to reproduce it against is hard to act on.

## License

By contributing, you agree that your contribution is licensed under the [MIT License](LICENSE), the
same licence as the rest of the project.
