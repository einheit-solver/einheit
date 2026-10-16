// An Einheit plugin in C++: the plugin `cpp-box`, with an LP backend, `box`, and a dual pricer,
// `largest`.
//
// `box` solves an LP without rows, where each column moves only within its bounds: a column whose
// cost improves the objective goes to the bound in that direction, and the problem is unbounded
// when that bound is infinite. A column without cost goes to the bound the setting `tie` names
// (`lower` or `upper`), or to 0 when that bound is infinite. A model with rows is refused.
//
// `largest` is the dual simplex's simplest leaving-row rule: the row whose basic variable is the
// most infeasible (Dantzig's rule). It runs inside the built-in dual simplex.
//
//     einheit lp box.mps --set plugins.path=cpp-box.so --set lp.use=cpp-box.box
//         --set lp.cpp-box.box.tie=upper
//     einheit lp model.mps --set plugins.path=cpp-box.so
//         --set lp.simplex.method.dual.pricing.use=cpp-box.largest

#include <einheit/plugin.hpp>

#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace ep = einheit::plugin;

class Box final : public ep::LpBackend {
public:
    explicit Box(const ep::Config& config) : tie_upper_(config.string("tie") == "upper") {}

    void solve(const ep::Lp& lp, const ep::SolveContext& ctx, ep::SolutionSink& out) override {
        if (lp.n_rows != 0) {
            throw ep::Error("the box backend solves only models without rows; this one has " +
                            std::to_string(lp.n_rows));
        }
        const double sign = lp.sense == EH_MAXIMIZE ? -1.0 : 1.0;  // minimize sign * obj
        std::vector<double> x(lp.n_cols);
        double objective = lp.obj_offset;
        for (std::size_t j = 0; j < lp.n_cols; ++j) {
            const double lower = lp.col_lower[j];
            const double upper = lp.col_upper[j];
            if (lower > upper) {
                out.status(EH_STATUS_INFEASIBLE);
                return;
            }
            const double cost = sign * lp.obj[j];
            double v;
            if (cost > 0.0) {
                v = lower;
            } else if (cost < 0.0) {
                v = upper;
            } else {
                v = tie_upper_ ? upper : lower;
                if (std::isinf(v)) {
                    v = std::isinf(lower) && std::isinf(upper) ? 0.0 : (std::isinf(lower) ? upper : lower);
                }
            }
            if (std::isinf(v)) {
                out.status(EH_STATUS_UNBOUNDED);
                return;
            }
            x[j] = v;
            objective += lp.obj[j] * v;
        }

        // One report, so the run's observers see the backend and its controllers may stop it.
        EhProgress progress{};
        progress.size = sizeof(EhProgress);
        progress.phase = EH_PHASE_OTHER;
        progress.event = EH_EVENT_PHASE_END;
        progress.iterations = lp.n_cols;
        progress.objective = objective;
        if (!ctx.report(progress)) {
            out.status(EH_STATUS_STOPPED, EH_STOP_CONTROLLER);
            return;
        }

        out.status(EH_STATUS_OPTIMAL);
        out.objective(objective);
        out.x(x);
        out.iterations(lp.n_cols);
    }

private:
    bool tie_upper_;
};

class Largest final : public ep::DualPricer {
public:
    explicit Largest(const ep::Config&) {}

    std::optional<std::size_t> choose(const ep::LeavingView& view) override {
        std::optional<std::size_t> best;
        double most = 0.0;
        for (std::size_t r = 0; r < view.infeasibility.size(); ++r) {
            if (view.infeasibility[r] > most) {
                most = view.infeasibility[r];
                best = r;
            }
        }
        return best;
    }
};

}  // namespace

EINHEIT_PLUGIN(ep::Plugin("cpp-box", "1.0.0")
                   .lp_backend<Box>("box")
                   .setting(ep::Setting::choice("tie", {"lower", "upper"}, "lower",
                                                "Where a column without cost goes."))
                   .dual_pricer<Largest>("largest"))
