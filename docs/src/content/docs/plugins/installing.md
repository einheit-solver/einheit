---
title: Building einheit with plugins
description: Add plugin crates to the einheit command with einheit plugin add, and remove, list, check and rebuild them.
sidebar:
  order: 5
---

Plugins are Rust crates compiled into the `einheit` binary. They are not loaded at run time.
`einheit plugin` keeps a list of plugin crates and rebuilds the binary from it.

You need a Rust toolchain, as for `cargo install einheit`.

## Add a plugin

```console
$ einheit plugin add einheit-custom-dual-simplex --version 0.2
```

This:

1. adds the crate to the plugin list,
2. generates a small crate whose `main` registers every listed plugin and runs the `einheit`
   command, and
3. runs `cargo install` on it, which replaces the `einheit` binary.

The first build compiles einheit in release mode and takes several minutes. The build directory is
kept, so later rebuilds compile only what changed.

The crate can come from crates.io, git, or a local directory:

```console
$ einheit plugin add my-plugin --version 1.2
$ einheit plugin add my-plugin --git https://github.com/me/my-plugin --branch main
$ einheit plugin add my-plugin --path ../my-plugin
```

A plugin crate must export `pub fn plugin() -> impl einheit::plugin::Plugin`. See
[Writing a plugin](/plugins/writing/).

Adding a plugin makes its parts available. It does not change what a run does until a setting
selects a part; see [Selecting plugins](/plugins/selecting/).

## Remove, list, check, rebuild

| Command | What it does |
| --- | --- |
| `einheit plugin remove CRATE` | Removes the crate from the list and rebuilds without it. |
| `einheit plugin list` | Prints the list and whether this binary links each crate. |
| `einheit plugin check` | Exits non-zero if the binary does not link every listed crate. |
| `einheit plugin rebuild` | Rebuilds from the list, for example after editing it by hand. |

`einheit --version` names the linked plugins:

```console
$ einheit --version
einheit 0.5.0 (plugins: einheit-custom-dual-simplex@0.2.1)
```

## When a build fails

The plugin list is the single source of truth. Every build starts from the whole list, so the order
you added plugins in does not matter.

If the build fails, for example because a plugin needs a different einheit version, the list is
restored and the installed binary is left as it was. After a successful build, the new binary runs
`einheit plugin check`. If that fails, the previous list is restored and the previous binary is
rebuilt.

The generated crate depends on the einheit version of the binary you run, so a plugin built against
another einheit version fails to compile rather than failing at run time.

## Where the files are

| What | Where |
| --- | --- |
| The plugin list | `$XDG_CONFIG_HOME/einheit/plugins.toml`, default `~/.config/einheit/plugins.toml` |
| The generated crate and its build | `$XDG_DATA_HOME/einheit/build/`, default `~/.local/share/einheit/build/` |
| The installed binary | the `bin/` directory of the running `einheit`, or `--root DIR` |

Set `EINHEIT_PLUGIN_HOME` to keep the list and the build in one directory instead.

The rebuilt binary keeps the Cargo features of the one you run, so a build with `stats` stays a
build with `stats`.

## Build against a local einheit checkout

To build against an einheit checkout rather than crates.io, pass its `einheit` crate directory:

```console
$ einheit plugin add my-plugin --path ../my-plugin --einheit-path ../einheit/crates/einheit
```

The path is recorded in the plugin list and used by later rebuilds.

## An example plugin

The einheit repository contains `crates/einheit-example-plugin`, a plugin with an LP backend, an
observer, and a controller with a setting. Copy it to start your own.
