/* The primal heuristic `round-down`: rounds each integer column of the LP point down, within its
 * bounds, and offers the point. On a model whose rows are `<=` rows with nonnegative
 * coefficients, such as a knapsack, the point is feasible. einheit checks every offered point, so
 * on another model an infeasible one is dropped. */
#include "items.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Keeps no state; create still returns a non-null pointer to a static byte. */
static char round_down_state;

static EhStatus round_down_create(const void *data, const EhConfig *config, void **state,
                                  EhError *error) {
    (void)data;
    (void)config;
    (void)error;
    *state = &round_down_state;
    return EH_OK;
}

static void round_down_destroy(void *state) { (void)state; }

static EhStatus round_down_run(void *state, const EhMipCtx *ctx, const double *x, size_t len,
                               EhError *error) {
    (void)state;
    const EhLp *lp = ctx->lp;
    double *point = malloc((len > 0 ? len : 1) * sizeof *point);
    if (point == NULL) {
        fail(error, "out of memory");
        return EH_ERROR;
    }
    double objective = lp->obj_offset;
    for (size_t j = 0; j < len; ++j) {
        double v = x[j];
        if (lp->col_type[j] != EH_COL_CONTINUOUS) {
            v = fmin(fmax(floor(v + 1e-9), lp->col_lower[j]), lp->col_upper[j]);
        }
        point[j] = v;
        objective += lp->obj[j] * v;
    }
    fprintf(stderr, "round-down: offering a point with objective %g\n", objective);
    /* einheit copies the point before offer_point returns. */
    EhStatus status = ctx->offer_point(ctx->host, point, len);
    free(point);
    if (status != EH_OK) {
        fail(error, "the point was refused");
        return EH_ERROR;
    }
    return EH_OK;
}

const EhMipHeuristicTable round_down_table = {
    .size = sizeof(EhMipHeuristicTable),
    .create = round_down_create,
    .destroy = round_down_destroy,
    /* The state is never written after create, so racers may call it at once. */
    .calls = EH_CALLS_CONCURRENT,
    /* At the root, after the cut loop; never at a node. */
    .at_root = EH_ROOT_INLINE,
    .node_every = 0,
    .run = round_down_run,
    /* Cheap enough to run inline, and it rounds the point it is handed. */
    .kind = EH_HEUR_LOCAL,
    .pinned = EH_JOB_NODE_POINT,
    .live = 0,
};
