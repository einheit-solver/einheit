// Einheit plugins in C++20: a header-only layer over the C ABI in einheit_plugin.h.
//
// A plugin derives from einheit::plugin::Observer, Controller, LpBackend, DualPricer, PrimalPricer or RatioTest, describes itself with
// einheit::plugin::Plugin, and exports it with EINHEIT_PLUGIN:
//
//     struct Budget final : einheit::plugin::Controller {
//         explicit Budget(const einheit::plugin::Config& c) : limit(c.integer("max_iterations")) {}
//         bool stop(const EhProgress& p) override { return p.iterations >= limit; }
//         std::int64_t limit;
//     };
//
//     EINHEIT_PLUGIN(einheit::plugin::Plugin("my-plugin", "1.0.0")
//                        .controller<Budget>("budget")
//                        .setting(einheit::plugin::Setting::integer(
//                            "max_iterations", 10000, "Stop after this many iterations.")))
//
// The rules of the C ABI hold here too, and this header enforces the ones it can:
//
// - Views are valid for one call. Lp, Config and the event structs are borrowed; copy what you keep.
// - Results go back through SolutionSink, which copies its arguments.
// - Nothing unwinds into Einheit. Every exception a component throws is caught at the boundary and
//   reported as an error with its what() message.
// - Observers and controllers may be called from several threads at once: guard their state.
//   A backend is called from one thread at a time.

#ifndef EINHEIT_PLUGIN_HPP
#define EINHEIT_PLUGIN_HPP

#include "einheit_plugin.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace einheit::plugin {

/// A view of a C ABI string.
[[nodiscard]] inline std::string_view view(EhStr s) noexcept {
    return s.len == 0 ? std::string_view{}
                      : std::string_view{reinterpret_cast<const char*>(s.ptr), s.len};
}

/// A C ABI string over a view; valid while the viewed characters are.
[[nodiscard]] inline EhStr str(std::string_view s) noexcept {
    return EhStr{reinterpret_cast<const std::uint8_t*>(s.data()), s.size()};
}

/// What a component throws to refuse with a message. Any std::exception is reported the same way;
/// this one only names the intent.
class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// An item's settings, every declared key present, at its default unless the run set it.
class Config {
public:
    explicit Config(const EhConfig& raw) noexcept : raw_(raw) {}

    [[nodiscard]] bool boolean(std::string_view key) const { return find(key, EH_VALUE_BOOL).boolean != 0; }
    [[nodiscard]] std::int64_t integer(std::string_view key) const { return find(key, EH_VALUE_INT).int_; }
    /// A number; an integer setting reads as one too.
    [[nodiscard]] double number(std::string_view key) const {
        const EhValue& v = lookup(key);
        if (v.kind == EH_VALUE_INT) {
            return static_cast<double>(v.int_);
        }
        return find(key, EH_VALUE_FLOAT).float_;
    }
    /// A string or a choice; the view is valid for the call that received the Config.
    [[nodiscard]] std::string_view string(std::string_view key) const {
        return view(find(key, EH_VALUE_STR).string);
    }

private:
    [[nodiscard]] const EhValue& lookup(std::string_view key) const {
        for (std::size_t i = 0; i < raw_.len; ++i) {
            if (view(raw_.entries[i].key) == key) {
                return raw_.entries[i].value;
            }
        }
        throw Error("no setting `" + std::string(key) + "` is declared");
    }
    [[nodiscard]] const EhValue& find(std::string_view key, EhValueKind kind) const {
        const EhValue& v = lookup(key);
        if (v.kind != kind) {
            throw Error("the setting `" + std::string(key) + "` has another type");
        }
        return v;
    }

    const EhConfig& raw_;
};

/// A setting an item declares. Settings attach to the item added just before them.
class Setting {
public:
    [[nodiscard]] static Setting boolean(std::string key, bool value, std::string help) {
        Setting s(std::move(key), std::move(help), EH_VALUE_BOOL);
        s.value_.boolean = value ? 1 : 0;
        return s;
    }
    [[nodiscard]] static Setting integer(std::string key, std::int64_t value, std::string help) {
        Setting s(std::move(key), std::move(help), EH_VALUE_INT);
        s.value_.int_ = value;
        return s;
    }
    [[nodiscard]] static Setting number(std::string key, double value, std::string help) {
        Setting s(std::move(key), std::move(help), EH_VALUE_FLOAT);
        s.value_.float_ = value;
        return s;
    }
    [[nodiscard]] static Setting string(std::string key, std::string value, std::string help) {
        Setting s(std::move(key), std::move(help), EH_VALUE_STR);
        s.text_ = std::move(value);
        return s;
    }
    [[nodiscard]] static Setting choice(std::string key, std::initializer_list<std::string> choices,
                                       std::string value, std::string help) {
        Setting s(std::move(key), std::move(help), EH_VALUE_CHOICE);
        s.choices_.assign(choices);
        s.text_ = std::move(value);
        return s;
    }

private:
    friend class Plugin;
    Setting(std::string key, std::string help, EhValueKind kind)
        : key_(std::move(key)), help_(std::move(help)), kind_(kind) {}

    std::string key_;
    std::string help_;
    EhValueKind kind_;
    EhValue value_{};
    std::string text_;
    std::vector<std::string> choices_;
};

/// A linear program, borrowed for the call: minimize or maximize obj·x + obj_offset subject to
/// row_lower <= A x <= row_upper and col_lower <= x <= col_upper, A stored by column.
struct Lp {
    explicit Lp(const EhLp& raw) noexcept
        : name(view(raw.name)),
          sense(raw.sense),
          n_rows(raw.n_rows),
          n_cols(raw.n_cols),
          obj_offset(raw.obj_offset),
          obj(raw.obj, raw.n_cols),
          col_ptr(raw.col_ptr, raw.n_cols + 1),
          row_idx(raw.row_idx, raw.nnz),
          val(raw.val, raw.nnz),
          col_lower(raw.col_lower, raw.n_cols),
          col_upper(raw.col_upper, raw.n_cols),
          row_lower(raw.row_lower, raw.n_rows),
          row_upper(raw.row_upper, raw.n_rows),
          col_type(raw.col_type, raw.n_cols) {}

    std::string_view name;
    EhSense sense;
    std::size_t n_rows;
    std::size_t n_cols;
    double obj_offset;
    std::span<const double> obj;
    std::span<const std::size_t> col_ptr;
    std::span<const std::size_t> row_idx;
    std::span<const double> val;
    std::span<const double> col_lower;
    std::span<const double> col_upper;
    std::span<const double> row_lower;
    std::span<const double> row_upper;
    std::span<const EhColType> col_type;
};

/// Where a backend writes its solution. Every setter copies its arguments.
class SolutionSink {
public:
    explicit SolutionSink(EhSolutionSink& raw) noexcept : raw_(raw) {}

    void status(EhSolveStatus status, EhStopReason stop = EH_STOP_CONCLUDED) {
        raw_.set_status(raw_.host, status, stop);
    }
    void objective(double value) { raw_.set_objective(raw_.host, value); }
    /// The primal point; throws unless it has the model's number of columns.
    void x(std::span<const double> x) {
        if (raw_.set_x(raw_.host, x.data(), x.size()) != EH_OK) {
            throw Error("the primal point does not have the model's number of columns");
        }
    }
    /// The row duals; throws unless they have the model's number of rows.
    void row_duals(std::span<const double> duals) {
        if (raw_.set_row_duals(raw_.host, duals.data(), duals.size()) != EH_OK) {
            throw Error("the row duals do not have the model's number of rows");
        }
    }
    void iterations(std::uint64_t n) { raw_.set_iterations(raw_.host, n); }

private:
    EhSolutionSink& raw_;
};

/// What a backend's solve is handed besides the model.
class SolveContext {
public:
    explicit SolveContext(const EhSolveCtx& raw) noexcept : raw_(raw) {}

    [[nodiscard]] std::size_t threads() const noexcept { return raw_.threads == 0 ? 1 : raw_.threads; }
    [[nodiscard]] double time_limit() const noexcept { return raw_.time_limit; }
    [[nodiscard]] std::uint64_t iteration_limit() const noexcept { return raw_.iteration_limit; }
    /// Report progress to the run's observers and controllers; false when a controller asks the
    /// solve to stop, which the backend then reports as stopped by a controller.
    [[nodiscard]] bool report(const EhProgress& progress) const {
        return raw_.report == nullptr || raw_.report(raw_.host, &progress) == EH_CONTINUE;
    }

private:
    const EhSolveCtx& raw_;
};

/// Something that watches solves. Every event is optional.
class Observer {
public:
    virtual ~Observer() = default;
    virtual void solve_start(const EhSolveInfo&) {}
    virtual void progress(const EhProgress&) {}
    virtual void solve_end(const EhSolution&) {}
    virtual void root(const EhSearchEvent&) {}
    virtual void incumbent(const EhSearchEvent&) {}
    virtual void nodes(const EhSearchEvent&) {}
    virtual void search_end(const EhSearchEvent&) {}
};

/// Something that may stop a solve: true stops it.
class Controller {
public:
    virtual ~Controller() = default;
    [[nodiscard]] virtual bool stop(const EhProgress& progress) = 0;
    [[nodiscard]] virtual bool stop_search(const EhSearchEvent&) { return false; }
};

/// The rows a dual pricer chooses the leaving row from: per basis row, the primal infeasibility of
/// its basic variable past the feasibility tolerance, `> 0` for a row that may leave.
struct LeavingView {
    explicit LeavingView(const EhLeavingView& raw) noexcept
        : infeasibility(raw.infeasibility, raw.n_rows) {}

    std::span<const double> infeasibility;
};

/// One dual pivot, taken before it: the leaving row, the entering column `B⁻¹a_q` (the pivot
/// element is `column[row]`), `‖B⁻ᵀe_r‖²`, and `τ = B⁻¹ρ` when the pricer requested it and no
/// refactorization intervened (empty otherwise).
struct DualPivot {
    explicit DualPivot(const EhDualPivot& raw) noexcept
        : row(raw.row),
          column(raw.column, raw.n_rows),
          rho_norm2(raw.rho_norm2),
          tau(raw.tau == nullptr ? std::span<const double>{}
                                 : std::span<const double>{raw.tau, raw.n_rows}) {}

    std::size_t row;
    std::span<const double> column;
    double rho_norm2;
    std::span<const double> tau;
};

/// The dual simplex's leaving-row rule. Einheit creates one per solve and calls it from one thread
/// at a time: `start` (or `resume` on a warm re-solve), `phase_start` as each dual phase begins,
/// then `choose` for each leaving row, `update` after each pivot and `refactorized` after each
/// refactorization. A choice that is not a row that may leave, or none while one exists, is
/// replaced by the row with the largest infeasibility, so a pricer cannot change the optimum.
class DualPricer {
public:
    virtual ~DualPricer() = default;
    /// What the pricer needs computed at each pivot: EH_REQUEST_TAU, or 0 for nothing.
    [[nodiscard]] virtual EhPricerRequests requests() const { return 0; }
    virtual void start(std::size_t /*n_rows*/) {}
    /// The leaving row, or no row.
    [[nodiscard]] virtual std::optional<std::size_t> choose(const LeavingView& view) = 0;
    virtual void update(const DualPivot&) {}
    /// A warm re-solve continues with this pricer; `same_basis` says whether it enters on the basis
    /// the previous solve left. By default it starts afresh.
    virtual void resume(std::size_t n_rows, bool /*same_basis*/) { start(n_rows); }
    virtual void phase_start(EhPhase) {}
    virtual void refactorized() {}
};

/// The variables a primal pricer chooses the entering variable from: per variable, its reduced
/// cost when moving it improves the objective, `0` for one that may not enter. A negative entry
/// enters by increasing, a positive one by decreasing.
struct EnteringView {
    explicit EnteringView(const EhEnteringView& raw) noexcept
        : reduced_cost(raw.reduced_cost, raw.n_vars) {}

    std::span<const double> reduced_cost;
};

/// One primal pivot: the entering variable, the leaving one (none when the entering variable moved
/// to its other bound), the pivot element, and the pivot row when the pricer requested it.
struct PrimalPivot {
    explicit PrimalPivot(const EhPrimalPivot& raw) noexcept
        : entering(raw.entering),
          leaving(raw.leaving == EH_NO_VARIABLE ? std::nullopt
                                                : std::optional<std::size_t>{raw.leaving}),
          pivot(raw.pivot),
          pivot_row(raw.pivot_row == nullptr ? std::span<const double>{}
                                             : std::span<const double>{raw.pivot_row, raw.n_vars}) {}

    std::size_t entering;
    std::optional<std::size_t> leaving;
    double pivot;
    std::span<const double> pivot_row;
};

/// The primal simplex's entering-variable rule. Einheit creates one per solve and calls it from
/// one thread at a time: `start`, then `choose` for each entering variable and `update` after each
/// pivot. A choice that may not enter, or none while one may, is replaced by the variable with the
/// largest reduced cost, so a pricer cannot change the optimum.
class PrimalPricer {
public:
    virtual ~PrimalPricer() = default;
    /// What the pricer needs computed at each pivot: EH_REQUEST_PIVOT_ROW, or 0 for nothing.
    [[nodiscard]] virtual EhPrimalRequests requests() const { return 0; }
    virtual void start(std::size_t /*n_vars*/) {}
    /// The entering variable, or none.
    [[nodiscard]] virtual std::optional<std::size_t> choose(const EnteringView& view) = 0;
    virtual void update(const PrimalPivot&) {}
};

/// The entering move a ratio test chooses the leaving row for: per basis row, the entering column,
/// the basic variable's value and bounds; the direction, the step to the entering variable's own
/// other bound, and the feasibility tolerance.
struct RatioView {
    explicit RatioView(const EhRatioView& raw) noexcept
        : column(raw.column, raw.n_rows),
          basic_value(raw.basic_value, raw.n_rows),
          basic_lower(raw.basic_lower, raw.n_rows),
          basic_upper(raw.basic_upper, raw.n_rows),
          dir(raw.dir),
          entering_flip(raw.entering_flip),
          feas_tol(raw.feas_tol) {}

    std::span<const double> column;
    std::span<const double> basic_value;
    std::span<const double> basic_lower;
    std::span<const double> basic_upper;
    double dir;
    double entering_flip;
    double feas_tol;
};

/// The primal simplex's leaving-row rule. `choose` returns a basis row, EH_RATIO_FLIP or
/// EH_RATIO_UNBOUNDED. Einheit takes the step to the chosen row's bound and keeps the choice only
/// when no basic variable then passes its bound by more than the feasibility tolerance; otherwise
/// the Harris two-pass test chooses.
class RatioTest {
public:
    virtual ~RatioTest() = default;
    [[nodiscard]] virtual std::size_t choose(const RatioView& view) = 0;
    virtual void reset() {}
    virtual void on_step() {}
};

/// Something that solves a whole LP. It sets at least the status.
class LpBackend {
public:
    virtual ~LpBackend() = default;
    virtual void solve(const Lp& lp, const SolveContext& ctx, SolutionSink& out) = 0;
};

namespace detail {

inline void report(EhError* error, const char* message) noexcept {
    if (error != nullptr && error->set != nullptr) {
        error->set(error->host, str(message));
    }
}

/// Run `f`, turning any exception into EH_ERROR with its message.
template <class F>
EhStatus guarded(EhError* error, F&& f) noexcept {
    try {
        std::forward<F>(f)();
        return EH_OK;
    } catch (const std::exception& e) {
        report(error, e.what());
    } catch (...) {
        report(error, "a C++ exception that is not a std::exception");
    }
    return EH_ERROR;
}

/// Run `f` where the C ABI has no error channel (an observer's event): an exception is dropped,
/// so it never unwinds into Einheit.
template <class F>
void swallowed(F&& f) noexcept {
    try {
        std::forward<F>(f)();
    } catch (...) {
    }
}

template <class Base>
using Factory = std::function<std::unique_ptr<Base>(const Config&)>;

template <class Base>
EhStatus create(const void* data, const EhConfig* config, void** state, EhError* error) noexcept {
    return guarded(error, [&] {
        const auto& factory = *static_cast<const Factory<Base>*>(data);
        std::unique_ptr<Base> made = factory(Config(*config));
        if (!made) {
            throw Error("the factory returned no component");
        }
        *state = made.release();
    });
}

template <class Base>
void destroy(void* state) noexcept {
    delete static_cast<Base*>(state);
}

inline Observer& observer(void* state) noexcept { return *static_cast<Observer*>(state); }

inline void on_solve_start(void* s, const EhSolveInfo* e) noexcept { swallowed([&] { observer(s).solve_start(*e); }); }
inline void on_progress(void* s, const EhProgress* e) noexcept { swallowed([&] { observer(s).progress(*e); }); }
inline void on_solve_end(void* s, const EhSolution* e) noexcept { swallowed([&] { observer(s).solve_end(*e); }); }
inline void on_root(void* s, const EhSearchEvent* e) noexcept { swallowed([&] { observer(s).root(*e); }); }
inline void on_incumbent(void* s, const EhSearchEvent* e) noexcept { swallowed([&] { observer(s).incumbent(*e); }); }
inline void on_nodes(void* s, const EhSearchEvent* e) noexcept { swallowed([&] { observer(s).nodes(*e); }); }
inline void on_search_end(void* s, const EhSearchEvent* e) noexcept { swallowed([&] { observer(s).search_end(*e); }); }

// A controller that throws asks to continue: an exception is no reason to stop a solve.
inline std::uint32_t poll(void* s, const EhProgress* p) noexcept {
    try {
        return static_cast<Controller*>(s)->stop(*p) ? EH_STOP : EH_CONTINUE;
    } catch (...) {
        return EH_CONTINUE;
    }
}
inline std::uint32_t poll_search(void* s, const EhSearchEvent* e) noexcept {
    try {
        return static_cast<Controller*>(s)->stop_search(*e) ? EH_STOP : EH_CONTINUE;
    } catch (...) {
        return EH_CONTINUE;
    }
}

inline EhStatus solve(void* state, const EhLp* lp, const EhSolveCtx* ctx, EhSolutionSink* out,
                      EhError* error) noexcept {
    return guarded(error, [&] {
        SolutionSink sink(*out);
        static_cast<LpBackend*>(state)->solve(Lp(*lp), SolveContext(*ctx), sink);
    });
}

inline DualPricer& pricer(void* state) noexcept { return *static_cast<DualPricer*>(state); }

// A pricer that throws from an event without an error channel is left as it is; the dual simplex's
// fallback keeps the solve correct.
inline EhPricerRequests pricer_requests(void* s) noexcept {
    try {
        return pricer(s).requests();
    } catch (...) {
        return 0;
    }
}
inline void pricer_start(void* s, std::size_t n) noexcept { swallowed([&] { pricer(s).start(n); }); }
inline EhStatus pricer_choose(void* s, const EhLeavingView* view, std::size_t* row,
                              EhError* error) noexcept {
    return guarded(error, [&] {
        const std::optional<std::size_t> chosen = pricer(s).choose(LeavingView(*view));
        *row = chosen.value_or(EH_NO_ROW);
    });
}
inline void pricer_update(void* s, const EhDualPivot* p) noexcept {
    swallowed([&] { pricer(s).update(DualPivot(*p)); });
}
inline void pricer_resume(void* s, std::size_t n, std::uint8_t same_basis) noexcept {
    swallowed([&] { pricer(s).resume(n, same_basis != 0); });
}
inline void pricer_phase_start(void* s, EhPhase phase) noexcept {
    swallowed([&] { pricer(s).phase_start(phase); });
}
inline void pricer_refactorized(void* s) noexcept { swallowed([&] { pricer(s).refactorized(); }); }

inline constexpr EhDualPricerTable dual_pricer_table{
    sizeof(EhDualPricerTable), &create<DualPricer>, &destroy<DualPricer>, &pricer_requests,
    &pricer_start,             &pricer_choose,      &pricer_update,       &pricer_resume,
    &pricer_phase_start,       &pricer_refactorized,
};

inline PrimalPricer& primal(void* state) noexcept { return *static_cast<PrimalPricer*>(state); }

inline EhPrimalRequests primal_requests(void* s) noexcept {
    try {
        return primal(s).requests();
    } catch (...) {
        return 0;
    }
}
inline void primal_start(void* s, std::size_t n) noexcept { swallowed([&] { primal(s).start(n); }); }
inline EhStatus primal_choose(void* s, const EhEnteringView* view, std::size_t* variable,
                              EhError* error) noexcept {
    return guarded(error, [&] {
        const std::optional<std::size_t> chosen = primal(s).choose(EnteringView(*view));
        *variable = chosen.value_or(EH_NO_VARIABLE);
    });
}
inline void primal_update(void* s, const EhPrimalPivot* p) noexcept {
    swallowed([&] { primal(s).update(PrimalPivot(*p)); });
}

inline constexpr EhPrimalPricerTable primal_pricer_table{
    sizeof(EhPrimalPricerTable), &create<PrimalPricer>, &destroy<PrimalPricer>, &primal_requests,
    &primal_start,               &primal_choose,        &primal_update,
};

inline RatioTest& ratio(void* state) noexcept { return *static_cast<RatioTest*>(state); }

inline EhStatus ratio_choose(void* s, const EhRatioView* view, std::size_t* choice,
                             EhError* error) noexcept {
    return guarded(error, [&] { *choice = ratio(s).choose(RatioView(*view)); });
}
inline void ratio_reset(void* s) noexcept { swallowed([&] { ratio(s).reset(); }); }
inline void ratio_on_step(void* s) noexcept { swallowed([&] { ratio(s).on_step(); }); }

inline constexpr EhRatioTestTable ratio_test_table{
    sizeof(EhRatioTestTable), &create<RatioTest>, &destroy<RatioTest>, &ratio_choose,
    &ratio_reset,             &ratio_on_step,
};

inline constexpr EhObserverTable observer_table{
    sizeof(EhObserverTable), &create<Observer>, &destroy<Observer>, &on_solve_start, &on_progress,
    &on_solve_end,           &on_root,          &on_incumbent,      &on_nodes,       &on_search_end,
};

inline constexpr EhControllerTable controller_table{
    sizeof(EhControllerTable), &create<Controller>, &destroy<Controller>, &poll, &poll_search,
};

}  // namespace detail

/// A plugin: its name, version and items. Build it once, in EINHEIT_PLUGIN; it owns every byte the
/// descriptor points to, so it must outlive the library's use, which EINHEIT_PLUGIN ensures.
class Plugin {
public:
    Plugin(std::string name, std::string version) : name_(std::move(name)), version_(std::move(version)) {}

    /// An observer named `name`, made by `factory(config)` for each run that selects it.
    Plugin& observer(std::string name, detail::Factory<Observer> factory) {
        return add(std::move(name), EH_KIND_OBSERVER, std::move(factory), &detail::observer_table, {});
    }
    /// An observer of type T, constructed from the item's Config.
    template <class T>
    Plugin& observer(std::string name) {
        static_assert(std::is_base_of_v<Observer, T> && std::is_constructible_v<T, const Config&>);
        return observer(std::move(name), [](const Config& c) { return std::make_unique<T>(c); });
    }

    Plugin& controller(std::string name, detail::Factory<Controller> factory) {
        return add(std::move(name), EH_KIND_CONTROLLER, std::move(factory), &detail::controller_table, {});
    }
    template <class T>
    Plugin& controller(std::string name) {
        static_assert(std::is_base_of_v<Controller, T> && std::is_constructible_v<T, const Config&>);
        return controller(std::move(name), [](const Config& c) { return std::make_unique<T>(c); });
    }

    /// A dual pricer: the dual simplex's leaving-row rule, selected by a run with
    /// `lp.simplex.method.dual.pricing.use = "<plugin>.<name>"`.
    Plugin& dual_pricer(std::string name, detail::Factory<DualPricer> factory) {
        return add(std::move(name), EH_KIND_DUAL_PRICER, std::move(factory),
                   &detail::dual_pricer_table, {});
    }
    template <class T>
    Plugin& dual_pricer(std::string name) {
        static_assert(std::is_base_of_v<DualPricer, T> && std::is_constructible_v<T, const Config&>);
        return dual_pricer(std::move(name), [](const Config& c) { return std::make_unique<T>(c); });
    }

    /// A primal pricer: the primal simplex's entering-variable rule, selected by a run with
    /// `lp.simplex.method.primal.pricing.use = "<plugin>.<name>"`.
    Plugin& primal_pricer(std::string name, detail::Factory<PrimalPricer> factory) {
        return add(std::move(name), EH_KIND_PRIMAL_PRICER, std::move(factory),
                   &detail::primal_pricer_table, {});
    }
    template <class T>
    Plugin& primal_pricer(std::string name) {
        static_assert(std::is_base_of_v<PrimalPricer, T> && std::is_constructible_v<T, const Config&>);
        return primal_pricer(std::move(name), [](const Config& c) { return std::make_unique<T>(c); });
    }

    /// A ratio test: the primal simplex's leaving-row rule, selected by a run with
    /// `lp.simplex.method.primal.ratio_test.use = "<plugin>.<name>"`.
    Plugin& ratio_test(std::string name, detail::Factory<RatioTest> factory) {
        return add(std::move(name), EH_KIND_RATIO_TEST, std::move(factory), &detail::ratio_test_table,
                   {});
    }
    template <class T>
    Plugin& ratio_test(std::string name) {
        static_assert(std::is_base_of_v<RatioTest, T> && std::is_constructible_v<T, const Config&>);
        return ratio_test(std::move(name), [](const Config& c) { return std::make_unique<T>(c); });
    }

    /// An LP backend. `reads` names the tables of the built-in simplex's settings it honours, as
    /// they sit under lp.simplex (e.g. "presolve"); a run that sets anything else is refused while
    /// it is selected.
    Plugin& lp_backend(std::string name, detail::Factory<LpBackend> factory,
                       std::initializer_list<std::string> reads = {}) {
        return add(std::move(name), EH_KIND_LP_BACKEND, std::move(factory), nullptr, reads);
    }
    template <class T>
    Plugin& lp_backend(std::string name, std::initializer_list<std::string> reads = {}) {
        static_assert(std::is_base_of_v<LpBackend, T> && std::is_constructible_v<T, const Config&>);
        return lp_backend(std::move(name), [](const Config& c) { return std::make_unique<T>(c); }, reads);
    }

    /// A setting of the item added just before it.
    Plugin& setting(Setting s) {
        if (items_.empty()) {
            throw std::logic_error("a setting belongs to an item: add the item first");
        }
        items_.back().settings.push_back(std::move(s));
        return *this;
    }

    /// The C descriptor. Every pointer in it points into this Plugin, which must not move or change
    /// afterwards.
    [[nodiscard]] const EhPlugin* descriptor() {
        items_c_.clear();
        for (Item& item : items_) {
            item.specs.clear();
            item.choice_strs.clear();
            for (const Setting& s : item.settings) {
                EhSettingSpec spec{};
                spec.size = sizeof(EhSettingSpec);
                spec.key = str(s.key_);
                spec.help = str(s.help_);
                spec.kind = s.kind_;
                spec.default_value = s.value_;
                spec.default_value.kind = s.kind_ == EH_VALUE_CHOICE ? EH_VALUE_STR : s.kind_;
                if (s.kind_ == EH_VALUE_STR || s.kind_ == EH_VALUE_CHOICE) {
                    spec.default_value.string = str(s.text_);
                }
                auto& choices = item.choice_strs.emplace_back();
                for (const std::string& c : s.choices_) {
                    choices.push_back(str(c));
                }
                spec.choices = choices.empty() ? nullptr : choices.data();
                spec.n_choices = choices.size();
                item.specs.push_back(spec);
            }
            if (item.kind == EH_KIND_LP_BACKEND) {
                item.reads_c.clear();
                for (const std::string& r : item.reads) {
                    item.reads_c.push_back(str(r));
                }
                item.backend_table = EhLpBackendTable{
                    sizeof(EhLpBackendTable),
                    item.reads_c.empty() ? nullptr : item.reads_c.data(),
                    item.reads_c.size(),
                    &detail::create<LpBackend>,
                    &detail::destroy<LpBackend>,
                    &detail::solve,
                };
                item.table = &item.backend_table;
            }
            EhItem c{};
            c.size = sizeof(EhItem);
            c.kind = str(item.kind);
            c.name = str(item.name);
            c.data = item.factory.get();
            c.table = item.table;
            c.settings = item.specs.empty() ? nullptr : item.specs.data();
            c.n_settings = item.specs.size();
            items_c_.push_back(c);
        }
        plugin_ = EhPlugin{
            sizeof(EhPlugin), EH_ABI_MAJOR, EH_ABI_MINOR, str(name_), str(version_),
            items_c_.empty() ? nullptr : items_c_.data(), items_c_.size(),
        };
        return &plugin_;
    }

private:
    struct Item {
        std::string name;
        std::string_view kind;
        std::shared_ptr<void> factory;  // a detail::Factory<Base>, type-erased
        const void* table = nullptr;
        std::vector<std::string> reads;
        std::vector<Setting> settings;
        // Filled by descriptor(); the C views point into these.
        std::vector<EhSettingSpec> specs;
        std::deque<std::vector<EhStr>> choice_strs;
        std::vector<EhStr> reads_c;
        EhLpBackendTable backend_table{};
    };

    template <class Base>
    Plugin& add(std::string name, std::string_view kind, detail::Factory<Base> factory,
                const void* table, std::initializer_list<std::string> reads) {
        if (!factory) {
            throw std::logic_error("an item needs a factory");
        }
        Item& item = items_.emplace_back();
        item.name = std::move(name);
        item.kind = kind;
        item.factory = std::make_shared<detail::Factory<Base>>(std::move(factory));
        item.table = table;
        item.reads.assign(reads);
        return *this;
    }

    std::string name_;
    std::string version_;
    // A deque: adding an item never moves the ones before it.
    std::deque<Item> items_;
    std::vector<EhItem> items_c_;
    EhPlugin plugin_{};
};

}  // namespace einheit::plugin

/// Export a plugin: defines einheit_plugin_entry, which builds the Plugin `expr` evaluates to on
/// the first call and returns its descriptor. Use it once per library. A Plugin that throws while
/// it is built (a setting before any item) leaves the entry returning null, which Einheit refuses
/// as not a plugin.
#define EINHEIT_PLUGIN(expr)                                                      \
    extern "C" const EhPlugin* einheit_plugin_entry(void) {                       \
        static const EhPlugin* const descriptor = []() noexcept -> const EhPlugin* { \
            try {                                                                 \
                static ::einheit::plugin::Plugin plugin = (expr);                 \
                return plugin.descriptor();                                       \
            } catch (...) {                                                       \
                return nullptr;                                                   \
            }                                                                     \
        }();                                                                      \
        return descriptor;                                                        \
    }

#endif  // EINHEIT_PLUGIN_HPP
