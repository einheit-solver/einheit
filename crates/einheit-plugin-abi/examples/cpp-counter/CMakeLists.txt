# A plugin written in C++: an observer and a controller. A project of its own: it needs only the
# installed SDK.
cmake_minimum_required(VERSION 3.25...3.31)
project(cpp_counter LANGUAGES CXX)

if(NOT TARGET einheit::plugin_cxx)
    find_package(einheit_plugin 0.3 CONFIG REQUIRED)
endif()

einheit_add_plugin(cpp-counter CXX SOURCES counter.cpp)
target_compile_options(cpp-counter PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Werror>)
