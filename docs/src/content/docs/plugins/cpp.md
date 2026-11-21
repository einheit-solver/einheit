---
title: Writing a plugin in C++
description: An einheit plugin written in C++20 with einheit/plugin.hpp — component classes for the four LP kinds, the Plugin builder, typed settings, and exceptions turned into errors at the boundary.
sidebar:
  order: 5
---

`einheit/plugin.hpp` is a header-only C++20 layer over the C header. You write a class per part,
describe the plugin with `einheit::plugin::Plugin`, and export it with `EINHEIT_PLUGIN`. The header
builds the C descriptor and the function tables, and catches every exception at the boundary.
Build the plugin with the CMake package described in [Building and packaging](/plugins/building/).

`einheit/plugin.hpp` covers the four LP kinds: LP backends, dual pricers, observers and
controllers. It has no classes for the four MIP kinds. A C++ plugin can implement a MIP kind
against the C header `einheit_mip_plugin.h`, with the C tables described in
[Writing a plugin in C](/plugins/c/#mip-items).

This page walks through the example plugin `cpp-box`, in
[`crates/einheit-plugin-sdk/examples/cpp-box`](https://github.com/einheit-solver/einheit/tree/main/crates/einheit-plugin-sdk/examples/cpp-box):
an LP backend, `box`, for models without rows.

## A backend

Derive from `einheit::plugin::LpBackend` and implement `solve`. A component is constructed from its
`Config`, which holds its settings:

```cpp
#include <einheit/plugin.hpp>

namespace ep = einheit::plugin;

class Box final : public ep::LpBackend {
public:
    explicit Box(const ep::Config& config) : tie_upper_(config.string("tie") == "upper") {}

    void solve(const ep::Model& lp, const ep::SolveContext& ctx, ep::SolutionSink& out) override {
        if (lp.n_rows != 0) {
            throw ep::Error("the box backend solves only models without rows");
        }
        std::vector<double> x(lp.n_cols);
        // ... each column to the bound its cost favours ...
        out.status(EH_STATUS_OPTIMAL);
        out.objective(objective);
        out.x(x);
        out.iterations(lp.n_cols);
    }

private:
    bool tie_upper_;
};
```

- `Model` is a view of the model for the call: `std::span`s over the objective, the column-wise matrix
  (`col_ptr`, `row_idx`, `val`) and the bounds. Copy what you keep.
- `SolutionSink` copies what you give it. Set at least the status. An optimum needs the objective
  and a point with one value per column; einheit refuses an answer without them, and refuses
  non-finite values.
- `SolveContext::report` passes progress to the run's observers and controllers. When it returns
  false, a controller asked to stop: report `EH_STATUS_STOPPED` with `EH_STOP_CONTROLLER`.

## The plugin

```cpp
EINHEIT_PLUGIN(ep::Plugin("cpp-box", "1.0.0")
                   .lp_backend<Box>("box")
                   .setting(ep::Setting::choice("tie", {"lower", "upper"}, "lower",
                                                "Where a column without cost goes.")))
```

A setting belongs to the item added just before it. The constructors are `Setting::boolean`,
`integer`, `number`, `string` and `choice`. `Config` reads them back with `boolean`, `integer`,
`number` and `string`.

A dual pricer derives from `einheit::plugin::DualPricer`: `choose` returns the leaving row from
the rows' infeasibilities, or no row, and the optional `update`, `start`, `resume`, `phase_start`
and `refactorized` keep its weights. Request `τ` by returning `EH_REQUEST_TAU` from `requests`; each
`update` then receives it. Add it with `.dual_pricer<T>("name")`. The example plugin's `largest` is
the simplest rule, and a run selects it with
`--set lp.simplex.method.dual.pricing.use=cpp-box.largest`.

Observers derive from `einheit::plugin::Observer` and override the events they want. Controllers
derive from `einheit::plugin::Controller` and return true from `stop` to stop the solve. Add them
with `.observer<T>("name")` and `.controller<T>("name")`. The example plugin `cpp-counter`, in
[`crates/einheit-plugin-sdk/examples/cpp-counter`](https://github.com/einheit-solver/einheit/tree/main/crates/einheit-plugin-sdk/examples/cpp-counter),
has one of each; its code and a run are on the [Observer](/plugins/kinds/observer/#example) and
[Controller](/plugins/kinds/controller/#example) pages. Each also takes a factory,
`std::function<std::unique_ptr<Base>(const Config&)>`, in place of the type.

## Exceptions and threads

- An exception thrown from `solve` or a constructor becomes an error, and the run reports its
  `what()` message. Nothing unwinds into einheit.
- An exception thrown from an observer's event is dropped, and one thrown from a controller lets
  the solve continue. Those calls have no way to report an error.
- Observers and controllers may be called from several threads at once: guard their state. A
  backend is called from one thread at a time.

## Use it

```console
$ einheit lp model.mps --set plugins.path=cpp-box.so --set lp.use=cpp-box.box \
    --set lp.cpp-box.box.tie=upper
```
