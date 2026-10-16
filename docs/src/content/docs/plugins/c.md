---
title: Writing a plugin in C
description: An einheit plugin written in C against einheit_plugin.h and einheit_mip_plugin.h — a static descriptor, function tables for each kind, settings, and the rules for memory and threads.
sidebar:
  order: 4
---

A C plugin is a shared library that defines `einheit_plugin_entry` and returns a descriptor of its
parts. It includes one header, `einheit_plugin.h`, and needs nothing else from einheit. A plugin
with items of the MILP kinds includes `einheit_mip_plugin.h` as well. Build it with
the CMake package described in [Building and packaging](/plugins/building/).

This page walks through the example plugin `c-counter`, in
[`crates/einheit-plugin-abi/examples/c-counter`](https://github.com/einheit-solver/einheit/tree/main/crates/einheit-plugin-abi/examples/c-counter).
It has two parts:

- the observer `count`, which counts a solve's progress reports and prints the count when the
  solve ends;
- the controller `stop`, which stops a solve after a number of iterations set by its setting
  `after`.

## The descriptor

Every structure in the descriptor starts with its own size, which is how einheit reads a plugin
built against an older minor version of the ABI. Set `size` with `sizeof`, and the ABI version with
the header's constants:

```c
#include <einheit_plugin.h>

#define EH_LITERAL(s) {(const uint8_t *)(s), sizeof(s) - 1}

static const EhItem items[] = {
    {
        .size = sizeof(EhItem),
        .kind = EH_LITERAL(EH_KIND_OBSERVER),
        .name = EH_LITERAL("count"),
        .table = &count_table,
    },
    {
        .size = sizeof(EhItem),
        .kind = EH_LITERAL(EH_KIND_CONTROLLER),
        .name = EH_LITERAL("stop"),
        .table = &stop_table,
        .settings = stop_settings,
        .n_settings = sizeof stop_settings / sizeof stop_settings[0],
    },
};

static const EhPlugin plugin = {
    .size = sizeof(EhPlugin),
    .abi_major = EH_ABI_MAJOR,
    .abi_minor = EH_ABI_MINOR,
    .name = EH_LITERAL("c-counter"),
    .version = EH_LITERAL("1.0.0"),
    .items = items,
    .n_items = sizeof items / sizeof items[0],
};

const EhPlugin *einheit_plugin_entry(void) { return &plugin; }
```

Strings are `EhStr`: a pointer and a length, UTF-8, not NUL-terminated. The descriptor must stay
valid while the library is loaded, which static data does. einheit never unloads a plugin library.

Names use lower-case ASCII letters, digits, `-` and `_`, and start with a letter. An item's name is
unique within its plugin.

## An observer

An observer's table holds `create`, `destroy` and the events it wants. Every event is optional;
leave the others null.

```c
typedef struct {
    atomic_uint_fast64_t reports;
} Count;

static EhStatus count_create(const void *data, const EhConfig *config, void **state,
                             EhError *error) {
    Count *c = malloc(sizeof *c);
    if (c == NULL) {
        fail(error, "out of memory");
        return EH_ERROR;
    }
    atomic_init(&c->reports, 0);
    *state = c;
    return EH_OK;
}

static void count_destroy(void *state) { free(state); }

static void count_progress(void *state, const EhProgress *progress) {
    atomic_fetch_add(&((Count *)state)->reports, 1);
}

static const EhObserverTable count_table = {
    .size = sizeof(EhObserverTable),
    .create = count_create,
    .destroy = count_destroy,
    .on_progress = count_progress,
    .on_solve_end = count_end,
};
```

einheit calls `create` once for each run that selects the observer, and `destroy` with the state
`create` made. Observers and controllers may be called from several threads at once, so the count
is atomic.

## A controller and its setting

A controller's `poll` returns `EH_STOP` to stop the solve, or `EH_CONTINUE`. Its setting is declared
with an `EhSettingSpec`, and `create` receives every declared setting in its `EhConfig`, at its
default unless the run set it:

```c
static const EhSettingSpec stop_settings[] = {
    {
        .size = sizeof(EhSettingSpec),
        .key = EH_LITERAL("after"),
        .help = EH_LITERAL("Stop once the solve has taken this many iterations; negative never stops."),
        .kind = EH_VALUE_INT,
        .default_value = {.kind = EH_VALUE_INT, .int_ = -1},
    },
};

static EhStatus stop_create(const void *data, const EhConfig *config, void **state,
                            EhError *error) {
    Stop *s = malloc(sizeof *s);
    /* ... */
    for (size_t i = 0; i < config->len; ++i) {
        const EhConfigEntry *e = &config->entries[i];
        if (e->key.len == 5 && memcmp(e->key.ptr, "after", 5) == 0) {
            s->after = e->value.int_;
        }
    }
    *state = s;
    return EH_OK;
}

static uint32_t stop_poll(void *state, const EhProgress *progress) {
    const Stop *s = state;
    return s->after >= 0 && progress->iterations >= (uint64_t)s->after ? EH_STOP : EH_CONTINUE;
}
```

einheit checks a run's settings against the declarations before the model is read: an unknown key
or a value of the wrong type stops the run with the key named.

## Errors

A function that can fail returns `EH_ERROR` and reports why through the `EhError` it was given.
Call its `set` at most once; einheit copies the message before `set` returns:

```c
static void fail(EhError *error, const char *message) {
    if (error != NULL && error->set != NULL) {
        EhStr m = {(const uint8_t *)message, strlen(message)};
        error->set(error->host, m);
    }
}
```

## Use it

```console
$ einheit lp model.mps --set plugins.path=c-counter.so \
    --set observers.use=c-counter.count \
    --set controllers.use=c-counter.stop --set controllers.c-counter.stop.after=100
```

## An LP backend and a dual pricer

An LP backend's table is an `EhLpBackendTable`: its `solve` reads the model from `EhLp` and
writes the result through the `EhSolutionSink`. A dual pricer's table is an `EhDualPricerTable`:
its `choose` writes the leaving row. The example plugin `c-box`, in
[`crates/einheit-plugin-abi/examples/c-box`](https://github.com/einheit-solver/einheit/tree/main/crates/einheit-plugin-abi/examples/c-box),
has one of each; its code and a run are on the [LP backend](/plugins/kinds/lp-backend/#example)
and [Dual pricer](/plugins/kinds/dual-pricer/#example) pages. The [plugin ABI](/plugins/abi/)
lists every field.

## MIP items

:::caution[Preview]
The MIP plugin kinds are part of the MILP preview. Their C tables may change in any release.
:::

The four kinds of the MILP search are declared in `einheit_mip_plugin.h`, which includes
`einheit_plugin.h`. The SDK's CMake package installs it with the target `einheit::mip_plugin_c`;
link it beside `einheit_add_plugin`:

```cmake
einheit_add_plugin(my-plugin SOURCES plugin.c brancher.c)
target_link_libraries(my-plugin PRIVATE einheit::mip_plugin_c)
```

Each item in the descriptor names its kind and points to its function table:

| Kind name | Table |
| --- | --- |
| `EH_KIND_MIP_BRANCHER` | `EhMipBrancherTable`: `create`, `destroy`, `branch`, and optionally `fork` and `observe` |
| `EH_KIND_MIP_HEURISTIC` | `EhMipHeuristicTable`: `create`, `destroy`, `calls`, `at_root`, `node_every`, `run` |
| `EH_KIND_MIP_SEPARATOR` | `EhMipSeparatorTable`: `create`, `destroy`, `calls`, `node_every`, `separate` |
| `EH_KIND_MIP_LAZY` | `EhMipLazyTable`: `create`, `destroy`, `calls`, `check` |

The example plugin `c-mip`, in
[`crates/einheit-plugin-abi/examples/c-mip`](https://github.com/einheit-solver/einheit/tree/main/crates/einheit-plugin-abi/examples/c-mip),
has one item of each kind, one source file each, and its descriptor in `plugin.c`. Each kind's page
shows its file and a run: [Brancher](/plugins/kinds/brancher/#example),
[Primal heuristic](/plugins/kinds/heuristic/#example),
[Cut separator](/plugins/kinds/separator/#example) and
[Lazy-constraint check](/plugins/kinds/lazy/#example-subtour-elimination-for-a-tsp). The fields
of each table are in [The plugin ABI](/plugins/abi/#the-mip-kinds).
