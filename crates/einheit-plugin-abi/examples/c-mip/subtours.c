/* The lazy-constraint check `subtours`: DFJ subtour elimination (Dantzig, Fulkerson and Johnson,
 * 1954) for a symmetric TSP written as a 2-matching: a binary column per edge, and per city a
 * degree row `sum of its edges = 2`. The check reads the cities off the model: an edge's endpoints
 * are the two degree rows its column has a coefficient 1 in. At an integer point it finds the
 * components the chosen edges form; when there is more than one, each component S gets the row
 * `sum of the edges inside S <= |S| - 1`, which the point violates. */
#include "items.h"

#include <math.h>
#include <stdlib.h>

static char subtours_state;

static EhStatus subtours_create(const void *data, const EhConfig *config, void **state,
                                EhError *error) {
    (void)data;
    (void)config;
    (void)error;
    *state = &subtours_state;
    return EH_OK;
}

static void subtours_destroy(void *state) { (void)state; }

static int is_degree_row(const EhLp *lp, size_t i) {
    return lp->row_lower[i] == 2.0 && lp->row_upper[i] == 2.0;
}

/* The root of v in the union-find `parent`, with the path halved on the way. */
static size_t find(size_t *parent, size_t v) {
    while (parent[v] != v) {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    return v;
}

static EhStatus subtours_check(void *state, const EhMipCtx *ctx, const double *x, size_t len,
                               EhRowSink *rows, EhError *error) {
    (void)state;
    (void)len;
    const EhLp *lp = ctx->lp;
    const size_t m = lp->n_rows > 0 ? lp->n_rows : 1;
    const size_t n = lp->n_cols > 0 ? lp->n_cols : 1;
    size_t *end_a = malloc(n * sizeof *end_a); /* SIZE_MAX for a column that is not an edge */
    size_t *end_b = malloc(n * sizeof *end_b);
    size_t *parent = malloc(m * sizeof *parent);
    unsigned char *city = calloc(m, 1);
    size_t *inside = malloc(n * sizeof *inside);
    double *ones = malloc(n * sizeof *ones);
    EhStatus status = EH_OK;
    if (!end_a || !end_b || !parent || !city || !inside || !ones) {
        fail(error, "out of memory");
        status = EH_ERROR;
        goto done;
    }

    /* Each column's endpoints, and the union of the chosen edges' endpoints. */
    for (size_t i = 0; i < lp->n_rows; ++i) {
        parent[i] = i;
    }
    for (size_t j = 0; j < lp->n_cols; ++j) {
        size_t ends[2];
        size_t count = 0;
        for (size_t k = lp->col_ptr[j]; k < lp->col_ptr[j + 1]; ++k) {
            if (lp->val[k] == 1.0 && is_degree_row(lp, lp->row_idx[k])) {
                if (count < 2) {
                    ends[count] = lp->row_idx[k];
                }
                ++count;
            }
        }
        end_a[j] = end_b[j] = SIZE_MAX;
        if (count == 2) {
            end_a[j] = ends[0];
            end_b[j] = ends[1];
            city[ends[0]] = city[ends[1]] = 1;
            if (x[j] > 0.5) {
                parent[find(parent, ends[0])] = find(parent, ends[1]);
            }
        }
    }

    /* One row per component, when there is more than one. */
    size_t first_root = SIZE_MAX;
    int several = 0;
    for (size_t v = 0; v < lp->n_rows; ++v) {
        if (city[v]) {
            size_t r = find(parent, v);
            if (first_root == SIZE_MAX) {
                first_root = r;
            } else if (r != first_root) {
                several = 1;
            }
        }
    }
    if (!several) {
        goto done; /* one tour: accept the point */
    }
    for (size_t root = 0; root < lp->n_rows && status == EH_OK; ++root) {
        if (!city[root] || find(parent, root) != root) {
            continue;
        }
        size_t size = 0;
        for (size_t v = 0; v < lp->n_rows; ++v) {
            size += city[v] && find(parent, v) == root;
        }
        size_t k = 0;
        for (size_t j = 0; j < lp->n_cols; ++j) {
            if (end_a[j] != SIZE_MAX && find(parent, end_a[j]) == root &&
                find(parent, end_b[j]) == root) {
                inside[k] = j;
                ones[k] = 1.0;
                ++k;
            }
        }
        status = rows->add_row(rows->host, inside, ones, k, -INFINITY, (double)size - 1.0);
        if (status != EH_OK) {
            fail(error, "the search refused a subtour row");
        }
    }

done:
    free(end_a);
    free(end_b);
    free(parent);
    free(city);
    free(inside);
    free(ones);
    return status;
}

const EhMipLazyTable subtours_table = {
    .size = sizeof(EhMipLazyTable),
    .create = subtours_create,
    .destroy = subtours_destroy,
    /* find() halves paths in its own arrays, which each call allocates, so calls may overlap. */
    .calls = EH_CALLS_CONCURRENT,
    .check = subtours_check,
};
