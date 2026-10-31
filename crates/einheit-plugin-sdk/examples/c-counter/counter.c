/* An Einheit plugin in C: the plugin `c-counter` with two items.
 *
 * - The observer `count` counts a solve's progress reports and prints the count and the
 *   objective when the solve ends.
 * - The controller `stop` stops a solve once it has taken `after` iterations; `after` is its
 *   setting, a negative value never stops.
 *
 * Select them with
 *
 *     einheit lp model.mps --set plugins.path=c-counter.so \
 *         --set observers.use=c-counter.count \
 *         --set controllers.use=c-counter.stop --set controllers.c-counter.stop.after=0
 */
#include <einheit_plugin.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A string literal as an EhStr. */
#define EH_LITERAL(s) {(const uint8_t *)(s), sizeof(s) - 1}

static void fail(EhError *error, const char *message) {
    if (error != NULL && error->set != NULL) {
        EhStr m = {(const uint8_t *)message, strlen(message)};
        error->set(error->host, m);
    }
}

/* ----------------------------------------------------------------------------------- count */

/* Observers may be called from several threads at once, so the count is atomic. */
typedef struct {
    atomic_uint_fast64_t reports;
} Count;

static EhStatus count_create(const void *data, const EhConfig *config, void **state,
                             EhError *error) {
    (void)data;
    (void)config;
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
    (void)progress;
    atomic_fetch_add(&((Count *)state)->reports, 1);
}

static void count_end(void *state, const EhSolution *solution) {
    fprintf(stderr, "c-counter: %llu progress reports, objective %.10g\n",
            (unsigned long long)atomic_load(&((Count *)state)->reports), solution->objective);
}

static const EhObserverTable count_table = {
    .size = sizeof(EhObserverTable),
    .create = count_create,
    .destroy = count_destroy,
    .on_progress = count_progress,
    .on_solve_end = count_end,
    /* Every other event is optional and left null. */
};

/* ------------------------------------------------------------------------------------ stop */

typedef struct {
    int64_t after;
} Stop;

static EhStatus stop_create(const void *data, const EhConfig *config, void **state,
                            EhError *error) {
    (void)data;
    Stop *s = malloc(sizeof *s);
    if (s == NULL) {
        fail(error, "out of memory");
        return EH_ERROR;
    }
    s->after = -1;
    /* Every declared setting is present, at its default unless the run set it. */
    for (size_t i = 0; i < config->len; ++i) {
        const EhConfigEntry *e = &config->entries[i];
        if (e->key.len == 5 && memcmp(e->key.ptr, "after", 5) == 0) {
            s->after = e->value.int_;
        }
    }
    *state = s;
    return EH_OK;
}

static void stop_destroy(void *state) { free(state); }

static uint32_t stop_poll(void *state, const EhProgress *progress) {
    const Stop *s = state;
    return s->after >= 0 && progress->iterations >= (uint64_t)s->after ? EH_STOP : EH_CONTINUE;
}

static const EhControllerTable stop_table = {
    .size = sizeof(EhControllerTable),
    .create = stop_create,
    .destroy = stop_destroy,
    .poll = stop_poll,
};

static const EhSettingSpec stop_settings[] = {
    {
        .size = sizeof(EhSettingSpec),
        .key = EH_LITERAL("after"),
        .help = EH_LITERAL("Stop once the solve has taken this many iterations; negative never stops."),
        .kind = EH_VALUE_INT,
        .default_value = {.kind = EH_VALUE_INT, .int_ = -1},
    },
};

/* ---------------------------------------------------------------------------------- plugin */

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
