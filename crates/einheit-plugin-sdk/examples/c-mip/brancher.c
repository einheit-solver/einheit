/* The brancher `max-cost`: branches on the fractional integer column whose objective coefficient
 * is largest in absolute value. With its setting `log`, it prints each decision to standard
 * error. */
#include "items.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int log;
} MaxCost;

static EhStatus max_cost_create(const void *data, const EhConfig *config, void **state,
                                EhError *error) {
    (void)data;
    MaxCost *b = malloc(sizeof *b);
    if (b == NULL) {
        fail(error, "out of memory");
        return EH_ERROR;
    }
    b->log = 0;
    for (size_t i = 0; i < config->len; ++i) {
        const EhConfigEntry *e = &config->entries[i];
        if (e->key.len == 3 && memcmp(e->key.ptr, "log", 3) == 0) {
            b->log = e->value.boolean != 0;
        }
    }
    *state = b;
    return EH_OK;
}

static void max_cost_destroy(void *state) { free(state); }

static EhStatus max_cost_branch(void *state, const EhMipCtx *ctx, const EhMipNode *node,
                                EhBranch *out, EhError *error) {
    (void)error;
    const MaxCost *b = state;
    const EhLp *lp = ctx->lp;
    size_t best = SIZE_MAX;
    for (size_t j = 0; j < node->n_x; ++j) {
        const double v = node->x[j];
        const int fractional = fabs(v - round(v)) > node->int_tol;
        const int integer = lp->col_type[j] != EH_COL_CONTINUOUS;
        if (integer && fractional && (best == SIZE_MAX || fabs(lp->obj[j]) > fabs(lp->obj[best]))) {
            best = j;
        }
    }
    if (best == SIZE_MAX) {
        return EH_OK; /* out is EH_BRANCH_DEFAULT already */
    }
    if (b->log) {
        fprintf(stderr, "max-cost: depth %u, branch on column %zu at %.4f\n", node->depth, best,
                node->x[best]);
    }
    out->kind = EH_BRANCH_ON;
    out->col = best;
    out->value = node->x[best];
    return EH_OK;
}

const EhMipBrancherTable max_cost_table = {
    .size = sizeof(EhMipBrancherTable),
    .create = max_cost_create,
    .destroy = max_cost_destroy,
    .branch = max_cost_branch,
    /* fork and observe are optional: each racer's state is created from the settings. */
};

const EhSettingSpec max_cost_settings[1] = {
    {
        .size = sizeof(EhSettingSpec),
        .key = EH_LITERAL("log"),
        .help = EH_LITERAL("Print each branching decision to standard error."),
        .kind = EH_VALUE_BOOL,
        .default_value = {.kind = EH_VALUE_BOOL, .boolean = 0},
    },
};
