# A plugin written in C: an LP backend and a dual pricer. A project of its own: it needs only the
# installed SDK.
cmake_minimum_required(VERSION 3.25...3.31)
project(c_box LANGUAGES C)

if(NOT TARGET einheit::plugin_c)
    find_package(einheit_plugin 0.4 CONFIG REQUIRED)
endif()

einheit_add_plugin(c-box SOURCES box.c)
target_compile_options(c-box PRIVATE
    $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Werror>)
# isinf comes from the C maths library, which glibc keeps apart from libc.
find_library(EINHEIT_EXAMPLE_LIBM m)
if(EINHEIT_EXAMPLE_LIBM)
    target_link_libraries(c-box PRIVATE ${EINHEIT_EXAMPLE_LIBM})
endif()
