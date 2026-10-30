---
title: Building and packaging a C or C++ plugin
description: Install the plugin SDK's CMake package, build a plugin with einheit_add_plugin, test it under AddressSanitizer, and install it into the user plugin folder.
sidebar:
  order: 6
---

The plugin SDK for C and C++ is a CMake package. It provides the C header (`einheit::plugin_c`),
the C++ layer (`einheit::plugin_cxx`), the C header of the MILP kinds (`einheit::mip_plugin_c`),
and `einheit_add_plugin`, which builds a plugin library.
It needs CMake 3.25 or newer, a C11 compiler, and for C++ a C++20 compiler.

## Install the SDK

The SDK is in the `einheit-plugin-abi` crate of the einheit repository:

```console
$ git clone https://github.com/einheit-solver/einheit
$ cmake -S einheit/crates/einheit-plugin-abi -B build -DEINHEIT_PLUGIN_BUILD_EXAMPLES=OFF
$ cmake --install build --prefix ~/.local/einheit-plugin-sdk
```

The package version is the plugin ABI version. While the ABI's major version is 0, a plugin must
be built against the same minor version as the einheit that loads it, so `find_package` accepts
only that minor version.

## Build a plugin

```cmake
cmake_minimum_required(VERSION 3.25...3.31)
project(my_plugin LANGUAGES CXX)

find_package(einheit_plugin 0.4 CONFIG REQUIRED)

einheit_add_plugin(my-plugin CXX SOURCES my_plugin.cpp)
```

```console
$ cmake -S . -B build -DCMAKE_PREFIX_PATH=~/.local/einheit-plugin-sdk
$ cmake --build build
```

`einheit_add_plugin(<name> [CXX] SOURCES <source>... [INSTALL_DESTINATION <dir>])`:

- builds a `MODULE` library: einheit loads it, and nothing links against it;
- exports only `einheit_plugin_entry`: everything else is hidden, including what the C++ standard
  library instantiates in the plugin;
- links `einheit::plugin_c`, or `einheit::plugin_cxx` with `CXX`;
- names the file `<name>` with the platform's shared-library suffix (`.so`, `.dylib`, `.dll`),
  the suffix einheit looks for when `plugins.path` names a directory;
- installs it to `INSTALL_DESTINATION` when one is given.

A plugin with items of the MILP kinds also links `einheit::mip_plugin_c`, which adds
`einheit_mip_plugin.h`:

```cmake
einheit_add_plugin(my-plugin SOURCES my_plugin.c)
target_link_libraries(my-plugin PRIVATE einheit::mip_plugin_c)
```

The examples in `crates/einheit-plugin-abi/examples/` are complete plugin projects to copy; see
[Examples](/plugins/examples/).

## Test under AddressSanitizer

The SDK's `CMakePresets.json` has an `asan` preset. einheit itself is not built with the sanitizer,
so its runtime is preloaded when einheit runs the plugin. Turn off leak detection: einheit keeps
its plugin libraries loaded until it exits, on purpose.

```console
$ export EINHEIT_EXECUTABLE=/path/to/einheit
$ export EINHEIT_PLUGIN_PRELOAD="$(cc -print-file-name=libasan.so):$(c++ -print-file-name=libstdc++.so)"  # Linux, GCC
$ export EINHEIT_PLUGIN_PRELOAD="$(cc -print-file-name=libclang_rt.asan_osx_dynamic.dylib)"  # macOS
$ cmake --workflow --preset asan
```

The preset builds the examples with `-fsanitize=address` and runs each through einheit. On Linux the
C++ runtime is preloaded after the sanitizer's: einheit does not link it, and without it the
sanitizer cannot intercept the first exception a C++ plugin throws.

## Install the plugin

Install the built library into the user plugin folder with `cargo einheit`, and every einheit host
finds it by name: the `einheit` command, the Python package and `Registry::discover`.

```console
$ cargo einheit install --file build/my-plugin.so
```

A solve then selects the plugin's parts by name. See [Loading plugins](/plugins/loading/) and
[Plugins in Python](/plugins/python/).
