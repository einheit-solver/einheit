# A plugin written in C++. A project of its own: it needs only the installed SDK.
cmake_minimum_required(VERSION 3.25...3.31)
project(cpp_box LANGUAGES CXX)

if(NOT TARGET einheit::plugin_cxx)
    find_package(einheit_plugin 0.3 CONFIG REQUIRED)
endif()

einheit_add_plugin(cpp-box CXX SOURCES box.cpp)
target_compile_options(cpp-box PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Werror>)
