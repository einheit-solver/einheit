// An Einheit plugin in C++: the plugin `cpp-counter`, with an observer, `count`, and a
// controller, `stop`. The same two items as the C example `c-counter`, written with
// einheit/plugin.hpp.
//
// - The observer `count` counts a solve's progress reports and prints the count and the
//   objective when the solve ends.
// - The controller `stop` stops a solve once it has taken `after` iterations; `after` is its
//   setting, a negative value never stops.
//
//     einheit lp model.mps --set plugins.path=cpp-counter.so
//         --set observers.use=cpp-counter.count
//         --set controllers.use=cpp-counter.stop --set controllers.cpp-counter.stop.after=0

#include <einheit/plugin.hpp>

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace {

namespace ep = einheit::plugin;

// Observers may be called from several threads at once, so the count is atomic.
class Count final : public ep::Observer {
public:
    explicit Count(const ep::Config&) {}

    void progress(const EhProgress&) override { reports_.fetch_add(1, std::memory_order_relaxed); }

    void solve_end(const EhSolution& solution) override {
        std::fprintf(stderr, "cpp-counter: %llu progress reports, objective %.10g\n",
                     static_cast<unsigned long long>(reports_.load()), solution.objective);
    }

private:
    std::atomic<std::uint64_t> reports_{0};
};

class Stop final : public ep::Controller {
public:
    // Every declared setting is present, at its default unless the run set it.
    explicit Stop(const ep::Config& config) : after_(config.integer("after")) {}

    bool stop(const EhProgress& progress) override {
        return after_ >= 0 && progress.iterations >= static_cast<std::uint64_t>(after_);
    }

private:
    std::int64_t after_;
};

}  // namespace

EINHEIT_PLUGIN(ep::Plugin("cpp-counter", "1.0.0")
                   .observer<Count>("count")
                   .controller<Stop>("stop")
                   .setting(ep::Setting::integer(
                       "after", -1,
                       "Stop once the solve has taken this many iterations; negative never stops.")))
