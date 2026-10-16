---
title: Distributing a plugin
description: Publish a Rust plugin as a crate on crates.io, ship a C or C++ plugin as a built library, and how users install either with cargo einheit or add a crate to their program.
sidebar:
  order: 7
---

A plugin is distributed as one package: a crate on crates.io for a plugin written in Rust, or a
built library for a plugin written in C or C++. Users install it into the user plugin folder with
`cargo einheit`, and the `einheit` command, the Python package and `Registry::discover` find it there
by name. A Rust program can also compile the crate into itself.

## Publish a Rust plugin

1. Name the plugin after its crate, so `cargo einheit install <crate>` installs the plugin users
   select as `<crate>.<item>`:

   ```rust
   fn plugin() -> Plugin {
       Plugin::new(env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"))
           // items …
   }

   einheit_plugin_sdk::export_plugin!(plugin);
   ```

2. Build both library types. `cdylib` is the library `cargo einheit` installs; `rlib` is what a Rust
   program links:

   ```toml
   [lib]
   crate-type = ["cdylib", "rlib"]
   ```

3. Depend on the plugin SDK of the einheit release you build for. While the plugin ABI version is
   0.x, an einheit release loads only plugins built for its own ABI version; `einheit --version`
   prints it on its `plugin ABI:` line.

4. Publish the crate:

   ```console
   $ cargo publish
   ```

Export one plugin per crate.

## Ship a C or C++ plugin

Attach the built library for each platform to a release of your project. Users install it with
`--file`:

```console
$ cargo einheit install --file ./libmy_plugin.so
```

See [Building and packaging](/plugins/building/) for building the library with the SDK's CMake
package.

## Install a plugin

| From | Command |
| --- | --- |
| crates.io | `cargo einheit install my-plugin` |
| A version | `cargo einheit install my-plugin@1.2` |
| A git repository | `cargo einheit install my-plugin --git https://github.com/acme/my-plugin --tag v1.2.0` |
| A local crate | `cargo einheit install --path ./my-plugin` |
| A built library | `cargo einheit install --file ./libmy_plugin.so` |

`cargo einheit list`, `update`, `remove` and `sync` manage what is installed. See
[Loading plugins](/plugins/loading/#install-a-plugin) for each command and for where the folder is.

After an einheit upgrade to a release with another plugin ABI version, rebuild the installed
plugins:

```console
$ cargo einheit update
```

## List a project's plugins

A project names the plugins it needs, with versions, in `einheit.toml` or in the `[tool.einheit]`
table of `pyproject.toml`:

```toml
[plugins]
require = { my-plugin = "1.2", tsp-cuts = { git = "https://github.com/acme/tsp-cuts", tag = "v0.3.0" } }
```

`cargo einheit sync` installs what the list requires, and a run refuses a plugin that is missing or
at another version. See [Loading plugins](/plugins/loading/#the-project-file).

## Add a plugin crate to a Rust program

A Rust program can compile a plugin crate into itself instead of installing its library. Add the
crate and name it once, so Rust links it:

```sh
cargo add my-plugin
```

```rust
use my_plugin as _;

let registry = einheit::plugin::Registry::builtin(); // holds my-plugin's parts
```

See [Writing a plugin in Rust](/plugins/writing/#add-a-plugin-to-your-own-program).

## Use a plugin from Python

A Python user installs the plugin with `cargo einheit install`, as above, and a solve names its
parts. There is no Python package for a plugin. Installing from crates.io builds the plugin, which
needs a Rust toolchain. See [Plugins in Python](/plugins/python/).
