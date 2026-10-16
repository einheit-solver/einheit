/* An Einheit plugin in C: the plugin `c-box`, with an LP backend, `box`, and a dual pricer,
 * `largest`. The same two items as the C++ example `cpp-box`, written against the C header alone.
 *
 * `box` solves an LP without rows, where each column moves only within its bounds: a column whose
 * cost improves the objective goes to the bound in that direction, and the problem is unbounded
 * when that bound is infinite. A column without cost goes to the bound the setting `tie` names
 * (`lower` or `upper`), or to 0 when that bound is infinite. A model with rows is refused.
 *
 * `largest` is the dual simplex's simplest leaving-row rule: the row whose basic variable is the
 * most infeasible (Dantzig's rule). It runs inside the built-in dual simplex.
 *
 *     einheit lp box.mps --set plugins.path=c-box.so --set lp.use=c-box.box
 *     einheit lp model.mps --set plugins.path=c-box.so \
 *         --set lp.simplex.method.dual.pricing.use=c-box.largest
 */
#include <einheit_plugin.h>

#include <math.h>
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

static int str_is(EhStr s, const char *literal) {
    size_t n = strlen(literal);
    return s.len == n && memcmp(s.ptr, literal, n) == 0;
}

/* ------------------------------------------------------------------------------------- box */

typedef struct {
    int tie_upper;
} Box;

static EhStatus box_create(const void *data, const EhConfig *config, void **state,
                           EhError *error) {
    (void)data;
    Box *b = malloc(sizeof *b);
    if (b == NULL) {
        fail(error, "out of memory");
        return EH_ERROR;
    }
    b->tie_upper = 0;
    /* Every declared setting is present, at its default unless the run set it. */
    for (size_t i = 0; i < config->len; ++i) {
        const EhConfigEntry *e = &config->entries[i];
        if (str_is(e->key, "tie")) {
            b->tie_upper = str_is(e->value.string, "upper");
        }
    }
    *state = b;
    return EH_OK;
}

static void box_destroy(void *state) { free(state); }

static EhStatus box_solve(void *state, const EhLp *lp, const EhSolveCtx *ctx,
                          EhSolutionSink *out, EhError *error) {
    const Box *b = state;
    if (lp->n_rows != 0) {
        fail(error, "the box backend solves only models without rows");
        return EH_ERROR;
    }
    double *x = malloc((lp->n_cols > 0 ? lp->n_cols : 1) * sizeof *x);
    if (x == NULL) {
        fail(error, "out of memory");
        return EH_ERROR;
    }
    const double sign = lp->sense == EH_MAXIMIZE ? -1.0 : 1.0; /* minimize sign * obj */
    double objective = lp->obj_offset;
    for (size_t j = 0; j < lp->n_cols; ++j) {
        const double lower = lp->col_lower[j];
        const double upper = lp->col_upper[j];
        if (lower > upper) {
            out->set_status(out->host, EH_STATUS_INFEASIBLE, EH_STOP_CONCLUDED);
            free(x);
            return EH_OK;
        }
        const double cost = sign * lp->obj[j];
        double v;
        if (cost > 0.0) {
            v = lower;
        } else if (cost < 0.0) {
            v = upper;
        } else {
            v = b->tie_upper ? upper : lower;
            if (isinf(v)) {
                v = isinf(lower) && isinf(upper) ? 0.0 : (isinf(lower) ? upper : lower);
            }
        }
        if (isinf(v)) {
            out->set_status(out->host, EH_STATUS_UNBOUNDED, EH_STOP_CONCLUDED);
            free(x);
            return EH_OK;
        }
        x[j] = v;
        objective += lp->obj[j] * v;
    }

    /* One report, so the run's observers see the backend and its controllers may stop it. */
    EhProgress progress = {
        .size = sizeof(EhProgress),
        .phase = EH_PHASE_OTHER,
        .event = EH_EVENT_PHASE_END,
        .iterations = lp->n_cols,
        .objective = objective,
    };
    if (ctx->report(ctx->host, &progress) == EH_STOP) {
        out->set_status(out->host, EH_STATUS_STOPPED, EH_STOP_CONTROLLER);
        free(x);
        return EH_OK;
    }

    /* The sink copies what it is given, so x can be freed once set_x returns. */
    EhStatus status = out->set_x(out->host, x, lp->n_cols);
    free(x);
    if (status != EH_OK) {
        fail(error, "the sink refused the point");
        return EH_ERROR;
    }
    out->set_objective(out->host, objective);
    out->set_iterations(out->host, lp->n_cols);
    out->set_status(out->host, EH_STATUS_OPTIMAL, EH_STOP_CONCLUDED);
    return EH_OK;
}

static const EhLpBackendTable box_table = {
    .size = sizeof(EhLpBackendTable),
    /* Reads none of the built-in simplex's settings. */
    .reads = NULL,
    .n_reads = 0,
    .create = box_create,
    .destroy = box_destroy,
    .solve = box_solve,
};

static const EhStr tie_choices[] = {EH_LITERAL("lower"), EH_LITERAL("upper")};

static const EhSettingSpec box_settings[] = {
    {
        .size = sizeof(EhSettingSpec),
        .key = EH_LITERAL("tie"),
        .help = EH_LITERAL("Where a column without cost goes."),
        .kind = EH_VALUE_CHOICE,
        .choices = tie_choices,
        .n_choices = sizeof tie_choices / sizeof tie_choices[0],
        /* A choice's default is a string value. */
        .default_value = {.kind = EH_VALUE_STR, .string = EH_LITERAL("lower")},
    },
};

/* --------------------------------------------------------------------------------- largest */

/* Keeps no state; create still returns a non-null pointer to a static byte. */
static char largest_state;

static EhStatus largest_create(const void *data, const EhConfig *config, void **state,
                               EhError *error) {
    (void)data;
    (void)config;
    (void)error;
    *state = &largest_state;
    return EH_OK;
}

static void largest_destroy(void *state) { (void)state; }

static EhStatus largest_choose(void *state, const EhLeavingView *view, size_t *row,
                               EhError *error) {
    (void)state;
    (void)error;
    size_t best = EH_NO_ROW;
    double most = 0.0;
    for (size_t r = 0; r < view->n_rows; ++r) {
        if (view->infeasibility[r] > most) {
            most = view->infeasibility[r];
            best = r;
        }
    }
    *row = best;
    return EH_OK;
}

static const EhDualPricerTable largest_table = {
    .size = sizeof(EhDualPricerTable),
    .create = largest_create,
    .destroy = largest_destroy,
    .choose = largest_choose,
    /* requests, start, update, resume, phase_start and refactorized are optional. */
};

/* ---------------------------------------------------------------------------------- plugin */

static const EhItem items[] = {
    {
        .size = sizeof(EhItem),
        .kind = EH_LITERAL(EH_KIND_LP_BACKEND),
        .name = EH_LITERAL("box"),
        .table = &box_table,
        .settings = box_settings,
        .n_settings = sizeof box_settings / sizeof box_settings[0],
    },
    {
        .size = sizeof(EhItem),
        .kind = EH_LITERAL(EH_KIND_DUAL_PRICER),
        .name = EH_LITERAL("largest"),
        .table = &largest_table,
    },
};

static const EhPlugin plugin = {
    .size = sizeof(EhPlugin),
    .abi_major = EH_ABI_MAJOR,
    .abi_minor = EH_ABI_MINOR,
    .name = EH_LITERAL("c-box"),
    .version = EH_LITERAL("1.0.0"),
    .items = items,
    .n_items = sizeof items / sizeof items[0],
};

const EhPlugin *einheit_plugin_entry(void) { return &plugin; }
