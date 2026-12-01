# The example plugins. Built in this tree with the SDK's own targets, or on their own against an
# installed SDK, which is how CI checks the installed package:
#
#   cmake -S examples -B build/consumer -DCMAKE_PREFIX_PATH=<install prefix>
#
# With EINHEIT_EXECUTABLE set to an einheit binary, each example is also run through it as a test;
# without it, there are no tests, and the presets' test step fails rather than pass on nothing.
cmake_minimum_required(VERSION 3.25...3.31)
project(einheit_plugin_examples LANGUAGES C CXX)

# Each example is a plugin project of its own, the shape a plugin author copies.
add_subdirectory(c-counter)
add_subdirectory(cpp-counter)
add_subdirectory(c-box)
add_subdirectory(cpp-box)
add_subdirectory(c-mip)

set(EINHEIT_EXECUTABLE "" CACHE FILEPATH "An einheit binary; when set, the examples run through it as tests")
set(EINHEIT_PLUGIN_PRELOAD "" CACHE STRING
    "Libraries to preload into einheit when the plugins are built with a sanitizer, `:`-separated: the sanitizer runtime, then on Linux the C++ runtime")
if(NOT EINHEIT_EXECUTABLE)
    return()
endif()

enable_testing()
set(models "${CMAKE_CURRENT_SOURCE_DIR}/models")

add_test(NAME c-counter-observes-a-solve
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/two-rows.mps"
        --set "plugins.path=$<TARGET_FILE:c-counter>"
        --set observers.use=c-counter.count)
set_tests_properties(c-counter-observes-a-solve PROPERTIES
    PASS_REGULAR_EXPRESSION "c-counter: [0-9]+ progress reports, objective -12")

add_test(NAME c-counter-stops-a-solve
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/two-rows.mps"
        --set "plugins.path=$<TARGET_FILE:c-counter>"
        --set controllers.use=c-counter.stop
        --set controllers.c-counter.stop.after=0)
set_tests_properties(c-counter-stops-a-solve PROPERTIES
    PASS_REGULAR_EXPRESSION "[Ss]topped|controller")

add_test(NAME cpp-box-solves-a-box
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/box.mps"
        --set "plugins.path=$<TARGET_FILE:cpp-box>"
        --set lp.use=cpp-box.box)
set_tests_properties(cpp-box-solves-a-box PROPERTIES
    PASS_REGULAR_EXPRESSION "-7")

add_test(NAME cpp-box-refuses-a-model-with-rows
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/two-rows.mps"
        --set "plugins.path=$<TARGET_FILE:cpp-box>"
        --set lp.use=cpp-box.box)
set_tests_properties(cpp-box-refuses-a-model-with-rows PROPERTIES
    PASS_REGULAR_EXPRESSION "only models without rows")

add_test(NAME cpp-box-setting-is-typed
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/box.mps"
        --set "plugins.path=$<TARGET_FILE:cpp-box>"
        --set lp.use=cpp-box.box
        --set lp.cpp-box.box.tie=sideways)
set_tests_properties(cpp-box-setting-is-typed PROPERTIES
    PASS_REGULAR_EXPRESSION "lower, upper")

add_test(NAME cpp-box-prices-the-dual-simplex
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/two-rows.mps"
        --set "plugins.path=$<TARGET_FILE:cpp-box>"
        --set lp.simplex.method.dual.pricing.use=cpp-box.largest)
set_tests_properties(cpp-box-prices-the-dual-simplex PROPERTIES
    PASS_REGULAR_EXPRESSION "-12")

# The C++ counter and the C box are the same plugins as the C counter and the C++ box, in the other
# language.
add_test(NAME cpp-counter-observes-a-solve
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/two-rows.mps"
        --set "plugins.path=$<TARGET_FILE:cpp-counter>"
        --set observers.use=cpp-counter.count)
set_tests_properties(cpp-counter-observes-a-solve PROPERTIES
    PASS_REGULAR_EXPRESSION "cpp-counter: [0-9]+ progress reports, objective -12")

add_test(NAME cpp-counter-stops-a-solve
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/two-rows.mps"
        --set "plugins.path=$<TARGET_FILE:cpp-counter>"
        --set controllers.use=cpp-counter.stop
        --set controllers.cpp-counter.stop.after=0)
set_tests_properties(cpp-counter-stops-a-solve PROPERTIES
    PASS_REGULAR_EXPRESSION "stopped by a controller")

add_test(NAME c-box-solves-a-box
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/box.mps" --solution
        --set "plugins.path=$<TARGET_FILE:c-box>"
        --set lp.use=c-box.box
        --set lp.c-box.box.tie=upper)
set_tests_properties(c-box-solves-a-box PROPERTIES
    PASS_REGULAR_EXPRESSION "sol.X3=5")

add_test(NAME c-box-refuses-a-model-with-rows
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/two-rows.mps"
        --set "plugins.path=$<TARGET_FILE:c-box>"
        --set lp.use=c-box.box)
set_tests_properties(c-box-refuses-a-model-with-rows PROPERTIES
    PASS_REGULAR_EXPRESSION "only models without rows")

add_test(NAME c-box-prices-the-dual-simplex
    COMMAND "${EINHEIT_EXECUTABLE}" lp "${models}/two-rows.mps" --stats
        --set "plugins.path=$<TARGET_FILE:c-box>"
        --set lp.simplex.method.dual.pricing.use=c-box.largest)
set_tests_properties(c-box-prices-the-dual-simplex PROPERTIES
    PASS_REGULAR_EXPRESSION "c-box.largest")

# The MILP kinds, on the knapsack the MILP guides use and the six-city TSP of the Rust TSP plugin.
# One racer, so each run takes one path.
set(knapsack "${CMAKE_CURRENT_SOURCE_DIR}/../../einheit/examples/knapsack.lp")
set(tsp6 "${CMAKE_CURRENT_SOURCE_DIR}/../../einheit/tests/tsp-plugin/tsp6.lp")
set(mip_common --workers 1 --set cli.preview_notice=false --set "plugins.path=$<TARGET_FILE:c-mip>")
# einheit's own default heuristics and separators off, so a plugin's runs alone.
set(no_heuristics --set mip.heuristics.fix_propagate.enabled=false
    --set mip.heuristics.pump_dp4.enabled=false)
set(no_cuts --set mip.cuts.cmir.enabled=false --set mip.cuts.aggregation.enabled=false
    --set mip.cuts.gmi.enabled=false)
# No cuts and no heuristics, so the root is the plain LP relaxation, whose only fractional column is
# column 4: the first branch shows the max-cost rule chose it. With either on, the root point
# depends on what they find first.
add_test(NAME c-mip-branches
    COMMAND "${EINHEIT_EXECUTABLE}" mip "${knapsack}" ${mip_common}
        ${no_cuts} ${no_heuristics}
        --set mip.branching.use=c-mip.max-cost --set mip.branching.c-mip.max-cost.log=true)
set_tests_properties(c-mip-branches PROPERTIES
    PASS_REGULAR_EXPRESSION "max-cost: depth 0, branch on column 4.*objective=29")

add_test(NAME c-mip-offers-a-point
    COMMAND "${EINHEIT_EXECUTABLE}" mip "${knapsack}" ${mip_common}
        ${no_heuristics} --set mip.heuristics.c-mip.round-down.enabled=true)
set_tests_properties(c-mip-offers-a-point PROPERTIES
    PASS_REGULAR_EXPRESSION "plugins.contributed=c-mip.round-down@1.0.0")

add_test(NAME c-mip-separates-a-cover
    COMMAND "${EINHEIT_EXECUTABLE}" mip "${knapsack}" ${mip_common} --stats
        ${no_cuts} --set mip.cuts.c-mip.cover.enabled=true)
set_tests_properties(c-mip-separates-a-cover PROPERTIES
    PASS_REGULAR_EXPRESSION "stats.root_cut_bound=30\n")

add_test(NAME c-mip-eliminates-subtours
    COMMAND "${EINHEIT_EXECUTABLE}" mip "${tsp6}" ${mip_common}
        --set mip.lazy.c-mip.subtours.enabled=true)
set_tests_properties(c-mip-eliminates-subtours PROPERTIES
    PASS_REGULAR_EXPRESSION "objective=52")

if(EINHEIT_PLUGIN_PRELOAD)
    # einheit itself is not built with the sanitizer, so its runtime is preloaded; einheit leaks
    # its loaded libraries and descriptors on purpose, so leak detection is off.
    if(APPLE)
        set(preload "DYLD_INSERT_LIBRARIES=${EINHEIT_PLUGIN_PRELOAD}")
    else()
        set(preload "LD_PRELOAD=${EINHEIT_PLUGIN_PRELOAD}")
    endif()
    get_property(tests DIRECTORY PROPERTY TESTS)
    set_tests_properties(${tests} PROPERTIES
        ENVIRONMENT "${preload};ASAN_OPTIONS=detect_leaks=0:abort_on_error=1")
endif()
