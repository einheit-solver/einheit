# A plugin written in C with an item of each MILP kind. A project of its own: it needs only the
# installed SDK, whose einheit::mip_plugin_c target carries the MILP header.
cmake_minimum_required(VERSION 3.25...3.31)
project(c_mip LANGUAGES C)

if(NOT TARGET einheit::mip_plugin_c)
    find_package(einheit_plugin 0.6 CONFIG REQUIRED)
endif()

einheit_add_plugin(c-mip SOURCES plugin.c brancher.c heuristic.c separator.c subtours.c)
target_link_libraries(c-mip PRIVATE einheit::mip_plugin_c)
target_compile_options(c-mip PRIVATE
    $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Werror>)
# fabs, floor and round come from the C maths library, which glibc keeps apart from libc.
find_library(EINHEIT_EXAMPLE_LIBM m)
if(EINHEIT_EXAMPLE_LIBM)
    target_link_libraries(c-mip PRIVATE ${EINHEIT_EXAMPLE_LIBM})
endif()
