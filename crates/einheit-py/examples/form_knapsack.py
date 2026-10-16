"""A knapsack in einheit.form: the model is written with no data, bound to data for a solver, and
solved with einheit.solve."""

import sys
from pathlib import Path

import einheit
import einheit.form as ef

m = ef.Model("pack")
items = m.set("Items")
value = m.param("value", index=items)
weight = m.param("weight", index=items)
capacity = m.param("capacity")
take = m.var("take", index=items, ub=1.0, vtype="bin")
i = items.element()
m.add(m.sum(i, weight[i] * take[i]) <= capacity, name="capacity")
m.maximize(m.sum(i, value[i] * take[i]))

# Before any data exists, the model says what it needs.
print(m.check_data({"Items": ["tent", "stove"]}).summary())

data = {
    "Items": ["tent", "stove", "food", "camera", "book"],
    "value": {"tent": 10, "stove": 7, "food": 9, "camera": 4, "book": 2},
    "weight": {"tent": 5, "stove": 3, "food": 4, "camera": 2, "book": 1},
    "capacity": 10,
}
problem = ef.problem(m, data)
print(problem)
sol = einheit.solve(problem)
print(sol.status, sol.objective)
print("packed:", sorted(name for name, v in sol.values.items() if v > 0.5))

# With a directory argument, write the model file and the data file `einheit form` reads.
if len(sys.argv) > 1:
    out = Path(sys.argv[1])
    m.save(out / "pack.efm")
    (out / "pack.efd").write_bytes(m.bind(data).data_bytes())
