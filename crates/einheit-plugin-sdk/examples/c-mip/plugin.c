/* An Einheit plugin in C with an item of each of the four MILP kinds: the plugin `c-mip`.
 *
 * - The brancher `max-cost` branches on the fractional column with the largest objective
 *   coefficient (brancher.c).
 * - The primal heuristic `round-down` rounds an LP point's integer columns down (heuristic.c).
 * - The cut separator `cover` adds cover inequalities for knapsack rows (separator.c).
 * - The lazy-constraint check `subtours` adds subtour elimination rows for a TSP (subtours.c).
 *
 * The same four items as the Rust examples: `max-cost`, `round-down` and `cover` in
 * einheit-example-plugin, `subtours` in the TSP plugin.
 */
#include "items.h"

static const EhItem items[] = {
    {
        .size = sizeof(EhItem),
        .kind = EH_LITERAL(EH_KIND_MIP_BRANCHER),
        .name = EH_LITERAL("max-cost"),
        .table = &max_cost_table,
        .settings = max_cost_settings,
        .n_settings = 1,
    },
    {
        .size = sizeof(EhItem),
        .kind = EH_LITERAL(EH_KIND_MIP_HEURISTIC),
        .name = EH_LITERAL("round-down"),
        .table = &round_down_table,
    },
    {
        .size = sizeof(EhItem),
        .kind = EH_LITERAL(EH_KIND_MIP_SEPARATOR),
        .name = EH_LITERAL("cover"),
        .table = &cover_table,
    },
    {
        .size = sizeof(EhItem),
        .kind = EH_LITERAL(EH_KIND_MIP_LAZY),
        .name = EH_LITERAL("subtours"),
        .table = &subtours_table,
    },
};

static const EhPlugin plugin = {
    .size = sizeof(EhPlugin),
    .abi_major = EH_ABI_MAJOR,
    .abi_minor = EH_ABI_MINOR,
    .name = EH_LITERAL("c-mip"),
    .version = EH_LITERAL("1.0.0"),
    .items = items,
    .n_items = sizeof items / sizeof items[0],
};

const EhPlugin *einheit_plugin_entry(void) { return &plugin; }
