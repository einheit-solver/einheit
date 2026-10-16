# A plugin written in C. A project of its own: it needs only the installed SDK.
cmake_minimum_required(VERSION 3.25...3.31)
project(c_counter LANGUAGES C)

if(NOT TARGET einheit::plugin_c)
    find_package(einheit_plugin 0.3 CONFIG REQUIRED)
endif()

einheit_add_plugin(c-counter SOURCES counter.c)
target_compile_options(c-counter PRIVATE
    $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Werror>)
