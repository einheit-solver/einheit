---
title: Loading plugins
description: How einheit finds plugins — the user plugin folder, a project's plugin list, plugins.path and EINHEIT_PLUGIN_PATH — and how a program loads them with Registry::discover or Registry::load.
sidebar:
  order: 8
---

einheit loads a plugin from its library file: `libmy_plugin.so` on Linux, `libmy_plugin.dylib` on
macOS, `my_plugin.dll` on Windows. A loaded plugin's parts are available to the run; none of them
runs until a setting selects it.

A plugin installed in the user plugin folder needs no path. A library anywhere else is named by
path.

## Install a plugin

`cargo einheit` installs plugins into the user plugin folder. Install it once:

```console
$ cargo install cargo-einheit
```

Then install a plugin crate. It builds the crate's library with cargo and copies it into the
folder:

```console
$ cargo einheit install my-plugin                      # from crates.io
$ cargo einheit install my-plugin@1.2                  # a version
$ cargo einheit install my-plugin --git https://github.com/acme/my-plugin --tag v1.2.0
$ cargo einheit install --path ./my-plugin             # a local crate
$ cargo einheit install --file ./libmy_plugin.so       # a library built elsewhere, such as a C plugin
```

```console
$ cargo einheit list                 # the installed plugins, their versions and sources
$ cargo einheit update               # rebuild every installed plugin
$ cargo einheit remove my-plugin
$ cargo einheit sync                 # install what the project file requires
```

`install` refuses a library built for another plugin ABI version than the `einheit` on `PATH`
loads; `einheit --version` prints it on its `plugin ABI:` line. After you upgrade einheit to a
release with another plugin ABI version, run `cargo einheit update`.

## The user plugin folder

The `einheit` command reads the user plugin folder:

| Platform | Folder |
| --- | --- |
| Linux | `~/.local/share/einheit/plugins`, or `$XDG_DATA_HOME/einheit/plugins` |
| macOS | `~/Library/Application Support/einheit/plugins` |
| Windows | `%APPDATA%\einheit\plugins` |

When `EINHEIT_HOME` is set, the folder is `$EINHEIT_HOME/plugins`.

Each plugin has a directory named after the plugin, holding its library and a `plugin.toml` written
by `cargo einheit`. A library copied in by hand works too, in a directory named after
its plugin or directly in the folder:

```text
plugins/
  my-plugin/
    plugin.toml
    libmy_plugin.so
```

einheit loads a plugin's library only when a setting names the plugin, for example
`--set lp.use=my-plugin.fast`. A name without a plugin, such as `fast`, loads every installed
plugin to find it. `einheit config` loads every installed plugin to list their parts.

A library in the folder that cannot be loaded prints a warning and is skipped. The run fails only
when a setting selects one of its parts. A library built for another plugin ABI version is skipped
with a warning before it is loaded.

To leave installed plugins out:

```toml
[plugins]
disable = ["my-plugin"]   # never load this plugin from the folder
discover = false          # do not read the folder at all
```

## The project file

A project can keep its settings in `einheit.toml`, or in the `[tool.einheit]` table of
`pyproject.toml`. The command reads the nearest one in the current directory or a directory above
it; when one directory has both, it reads `einheit.toml`. Its settings apply before `--config` and
`--set`, which override them. Its `mip` table applies to MIP solves and its `lp` table to LP
solves.

The project file can list the plugins the project needs, with versions:

```toml
[plugins]
require = { my-plugin = "1.2", tsp-cuts = { version = "0.3", git = "https://github.com/acme/tsp-cuts" } }
```

A version follows Cargo's rules: `"1.2"` accepts 1.2.0 and later 1.x versions. `cargo einheit sync` installs
what the list requires: a version string from crates.io, a table with `git` (and `tag`, `branch` or
`rev`) or `path` (relative to the project file) from there, and `crate` when the crate's name is not
the plugin's. A run is refused before the model is read when a listed plugin is not installed, or
is installed at a version the list does not accept:

```text
einheit lp: `/home/me/project/einheit.toml` requires the plugin `my-plugin` ^1.2, and the installed one is 1.1.0; run `cargo einheit sync` to install the version it requires
```

## The plugin path

The `einheit` command loads the libraries named in two places, in this order:

1. **`EINHEIT_PLUGIN_PATH`**, an environment variable listing files or directories, separated the
   way `PATH` is (`:` on Linux and macOS, `;` on Windows).
2. **`plugins.path`**, a solver setting listing files or directories.

```toml
[plugins]
path = ["/opt/einheit/plugins", "./libmy_plugin.so"]
```

```console
$ einheit lp model.mps --set plugins.path=/opt/einheit/plugins
$ EINHEIT_PLUGIN_PATH=/opt/einheit/plugins einheit lp model.mps
```

A file is loaded as a plugin. A directory loads every file in it whose name ends in the platform's
library suffix (`.so`, `.dylib` or `.dll`), in name order. Subdirectories are not searched.

A library named by path wins over an installed plugin of the same name.

`plugins.path` is a solver setting like any other: it can be set in a `--config` file or with
`--set`, and `einheit config` prints it.

## When loading fails

The run stops before the model is read, and the error names the library. A library named in
`EINHEIT_PLUGIN_PATH` fails with the prefix `einheit:`, one named in `plugins.path` with the
prefix of the subcommand, such as `einheit lp:`:

```text
einheit lp: the plugin library `/opt/plugins/libold.so` could not be loaded: …
einheit lp: the plugin `old` is refused: it was built for plugin ABI 0.5, and this einheit reads 0.6
einheit lp: two plugins are named `my-plugin`
```

A library is refused when it cannot be opened, has no `einheit_plugin_entry` function, was built
for another plugin ABI version, or breaks the ABI in another way that einheit can see: a table
smaller than the ABI's, a missing function, a name outside the allowed characters. Two libraries
that declare the same plugin name cannot both be loaded.

## See what is loaded

`einheit --version` names the loaded plugins other than einheit's own, as `name@version`, when the
plugins come from `EINHEIT_PLUGIN_PATH`:

```console
$ EINHEIT_PLUGIN_PATH=/opt/einheit/plugins einheit --version
einheit 0.8.0-rc.17
build: …
commit: …
profile: dist
pgo: none
plugin ABI: 0.5
plugins: my-plugin@0.1.0
```

`einheit -V` prints the one-line form, `einheit 0.8.0-rc.17 (plugins: my-plugin@0.1.0)`.

`einheit config` lists the parts every loaded plugin offers and each part's settings. Every solve
names the backend and its plugin on the Solve row.

## Libraries stay loaded

A loaded library stays in the process until it exits. einheit does not unload plugins.

## Load from a Rust program

`Registry::builtin()` holds einheit's own parts and nothing from the user's configuration.
`Registry::discover()` adds the libraries in `EINHEIT_PLUGIN_PATH` and every plugin in the user
plugin folder:

```rust
use einheit::plugin::Registry;

let registry = Registry::discover()?;
for warning in registry.warnings() {
    eprintln!("warning: {warning}");
}
```

`Registry::load` loads one library by path:

```rust
use einheit::plugin::Registry;

let mut registry = Registry::builtin();
let info = registry.load("/opt/einheit/plugins/libmy_plugin.so")?;
println!("loaded {info}"); // my-plugin@0.1.0
```

`Registry::load` returns the same errors the command prints.
