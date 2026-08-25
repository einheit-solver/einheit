# Vendored faces

`Satoshi-Variable.woff2` — the brand face. Same file as
`web/packages/landing/src/fonts/satoshi/`, vendored a second time rather than
imported across package boundaries: the docs site is a separate Astro build with
its own dependency graph, and reaching into the web workspace for an asset would
couple two things that ship independently.

**Licence: ITF FFL 2.0, not OFL.** `FFL.txt` is the full text. It carries a
condition on the *repository* rather than on the site — read
`web/packages/landing/src/fonts/satoshi/README.md` before this repo is made
public.

Everything else on this site is IBM Plex, installed from `@fontsource`.
See [[typefaces]] for which face does what, and why the docs keep Plex for body
copy while the landing does not.
