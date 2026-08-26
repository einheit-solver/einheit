# Fonts

## Satoshi — not vendored in this directory

`Satoshi-Variable.woff2`, the brand face, is **not committed here** and is excluded from the public
mirror (`public-mirror` epic). It is licensed under the **ITF Free Font License (FFL) 2.0** — a free
license, but not a redistribution-permissive one. §01 explicitly permits self-hosting a copy you
obtained yourself (standard webfont technologies such as CSS `@font-face`); §02 just as explicitly
forbids "distributing the Font Software through another font website, font library, marketplace,
**repository**, download service, application or platform, … or any other means." Committing the
file into a public git repository is exactly that distribution channel, so it stays private.

This is not a workaround — the license explicitly contemplates each user getting their own copy:

> Any third party wishing to use the Font Software must obtain their own copy directly from
> Fontshare and be independently bound by this License.

### Building with the real brand face

1. Download `Satoshi-Variable.woff2` from <https://www.fontshare.com/fonts/satoshi>.
2. Place it in this directory: `docs/src/fonts/Satoshi-Variable.woff2`.
3. Build as usual (`just docs` / `just docs-dev`).

**Do not commit the file.** It is in `.gitignore` for exactly this reason.

### Without it

The site builds and renders correctly with nothing in this directory. `../styles/custom.css`'s
`@font-face` rule points at a file that may not exist, and every token that names `'Satoshi'` lists
`'IBM Plex Sans'` (installed unconditionally via `@fontsource`, see below) and the system sans-serif
as fallbacks — a missing `@font-face` source simply fails to match and the browser moves to the next
name in the stack. You lose the brand face, not the site.

## Everything else

Everything else here — `FFL.txt` — is the full license text for reference; it travels with the font,
so it stays private for the same reason and by the same mechanism. Body and UI type outside the
brand face is IBM Plex, installed from `@fontsource`, no license constraint, always present.
