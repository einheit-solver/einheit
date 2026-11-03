/* The cut separator `cover`: cover inequalities for the model's knapsack rows, the `<=` rows
 * whose columns are all binary with positive coefficients. For such a row sum a_j x_j <= b, a set
 * C of its columns with sum_{j in C} a_j > b is a cover, and no feasible point sets every column
 * of C to 1, so sum_{j in C} x_j <= |C| - 1 holds for every integer-feasible point. The separator
 * builds a cover from the columns with the largest LP values and adds the row when the LP point
 * violates it. */
#include "items.h"

#include <math.h>
#include <stdlib.h>

static char cover_state;

static EhStatus cover_create(const void *data, const EhConfig *config, void **state,
                             EhError *error) {
    (void)data;
    (void)config;
    (void)error;
    *state = &cover_state;
    return EH_OK;
}

static void cover_destroy(void *state) { (void)state; }

/* qsort has no context argument, so the comparison reads the LP point from the entries. */
typedef struct {
    size_t col;
    double a;
    double x;
} Entry;

/* Largest LP value first; ties by column, so the cover does not depend on the sort. */
static int by_value(const void *l, const void *r) {
    const Entry *a = l;
    const Entry *b = r;
    if (a->x != b->x) {
        return a->x > b->x ? -1 : 1;
    }
    return a->col < b->col ? -1 : (a->col > b->col);
}

static EhStatus cover_separate(void *state, const EhMipCtx *ctx, const double *x, size_t len,
                               EhRowSink *rows, EhError *error) {
    (void)state;
    (void)len;
    const EhLp *lp = ctx->lp;
    Entry *entries = malloc((lp->n_cols > 0 ? lp->n_cols : 1) * sizeof *entries);
    size_t *cover = malloc((lp->n_cols > 0 ? lp->n_cols : 1) * sizeof *cover);
    double *ones = malloc((lp->n_cols > 0 ? lp->n_cols : 1) * sizeof *ones);
    if (entries == NULL || cover == NULL || ones == NULL) {
        free(entries);
        free(cover);
        free(ones);
        fail(error, "out of memory");
        return EH_ERROR;
    }
    EhStatus status = EH_OK;
    for (size_t i = 0; i < lp->n_rows && status == EH_OK; ++i) {
        if (!isinf(lp->row_lower[i]) || isinf(lp->row_upper[i])) {
            continue; /* not a <= row */
        }
        /* The row's entries; the matrix is stored by column, so scan every column. */
        size_t n = 0;
        int knapsack = 1;
        for (size_t j = 0; j < lp->n_cols && knapsack; ++j) {
            for (size_t k = lp->col_ptr[j]; k < lp->col_ptr[j + 1]; ++k) {
                if (lp->row_idx[k] == i) {
                    knapsack = lp->col_type[j] == EH_COL_BINARY && lp->val[k] > 0.0;
                    entries[n++] = (Entry){j, lp->val[k], x[j]};
                }
            }
        }
        if (!knapsack) {
            continue;
        }
        qsort(entries, n, sizeof *entries, by_value);
        double weight = 0.0;
        double lhs = 0.0;
        size_t size = 0;
        while (size < n && weight <= lp->row_upper[i]) {
            cover[size] = entries[size].col;
            ones[size] = 1.0;
            weight += entries[size].a;
            lhs += entries[size].x;
            ++size;
        }
        if (weight <= lp->row_upper[i]) {
            continue; /* every column fits: the row has no cover */
        }
        const double rhs = (double)size - 1.0;
        if (lhs > rhs + 1e-6) {
            status = rows->add_row(rows->host, cover, ones, size, -INFINITY, rhs);
            if (status != EH_OK) {
                fail(error, "the search refused a cover row");
            }
        }
    }
    free(entries);
    free(cover);
    free(ones);
    return status;
}

const EhMipSeparatorTable cover_table = {
    .size = sizeof(EhMipSeparatorTable),
    .create = cover_create,
    .destroy = cover_destroy,
    .calls = EH_CALLS_CONCURRENT,
    /* At the root only. */
    .node_every = 0,
    .separate = cover_separate,
};
