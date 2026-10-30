# The CMake package of Einheit's plugin SDK: the C header (einheit::plugin_c), the C++20 layer over
# it (einheit::plugin_cxx), the C header of the MILP search's item kinds (einheit::mip_plugin_c),
# and einheit_add_plugin, which builds a plugin library.
#
#   cmake --workflow --preset dev              # build and test the examples in this tree
#   cmake --install build/dev --prefix <dir>   # install the package
#
# A plugin project then writes find_package(einheit_plugin 0.4 CONFIG REQUIRED).
cmake_minimum_required(VERSION 3.25...3.31)

# The package version is the ABI version, read from the header that defines it.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/include/einheit_plugin.h" einheit_abi_defines
     REGEX "^#define EH_ABI_(MAJOR|MINOR) [0-9]+$")
string(REGEX REPLACE ".*EH_ABI_MAJOR ([0-9]+).*" "\\1" einheit_abi_major "${einheit_abi_defines}")
string(REGEX REPLACE ".*EH_ABI_MINOR ([0-9]+).*" "\\1" einheit_abi_minor "${einheit_abi_defines}")

project(einheit_plugin
    VERSION ${einheit_abi_major}.${einheit_abi_minor}
    DESCRIPTION "The SDK of Einheit's plugins: the C ABI header and its C++20 layer"
    LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

add_library(einheit_plugin_c INTERFACE)
add_library(einheit::plugin_c ALIAS einheit_plugin_c)
target_sources(einheit_plugin_c INTERFACE
    FILE_SET HEADERS BASE_DIRS include FILES include/einheit_plugin.h)
target_compile_features(einheit_plugin_c INTERFACE c_std_11)
set_target_properties(einheit_plugin_c PROPERTIES EXPORT_NAME plugin_c)

add_library(einheit_plugin_cxx INTERFACE)
add_library(einheit::plugin_cxx ALIAS einheit_plugin_cxx)
target_sources(einheit_plugin_cxx INTERFACE
    FILE_SET HEADERS BASE_DIRS include FILES include/einheit/plugin.hpp)
target_link_libraries(einheit_plugin_cxx INTERFACE einheit_plugin_c)
target_compile_features(einheit_plugin_cxx INTERFACE cxx_std_20)
set_target_properties(einheit_plugin_cxx PROPERTIES EXPORT_NAME plugin_cxx)

# The MILP kinds' header is generated in the einheit-mip-abi crate beside this one, and includes
# einheit_plugin.h; both install into the same include directory.
set(einheit_mip_abi_include "${CMAKE_CURRENT_SOURCE_DIR}/../einheit-mip-abi/include")
add_library(einheit_mip_plugin_c INTERFACE)
add_library(einheit::mip_plugin_c ALIAS einheit_mip_plugin_c)
target_sources(einheit_mip_plugin_c INTERFACE
    FILE_SET HEADERS BASE_DIRS "${einheit_mip_abi_include}"
    FILES "${einheit_mip_abi_include}/einheit_mip_plugin.h")
target_link_libraries(einheit_mip_plugin_c INTERFACE einheit_plugin_c)
set_target_properties(einheit_mip_plugin_c PROPERTIES EXPORT_NAME mip_plugin_c)

include(cmake/EinheitPlugin.cmake)

set(einheit_plugin_config_dir "${CMAKE_INSTALL_DATADIR}/cmake/einheit_plugin")
install(TARGETS einheit_plugin_c einheit_plugin_cxx einheit_mip_plugin_c
    EXPORT einheit_pluginTargets
    FILE_SET HEADERS)
install(EXPORT einheit_pluginTargets
    NAMESPACE einheit::
    DESTINATION "${einheit_plugin_config_dir}")
configure_package_config_file(cmake/einheit_pluginConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/einheit_pluginConfig.cmake"
    INSTALL_DESTINATION "${einheit_plugin_config_dir}")
# While the ABI's major version is 0, a plugin must match its minor version exactly (the ABI
# crate's versioning rule), so the package is compatible only within one minor version. From 1.0
# on this becomes SameMajorVersion.
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/einheit_pluginConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion
    ARCH_INDEPENDENT)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/einheit_pluginConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/einheit_pluginConfigVersion.cmake"
    cmake/EinheitPlugin.cmake
    DESTINATION "${einheit_plugin_config_dir}")

option(EINHEIT_PLUGIN_BUILD_EXAMPLES "Build the example plugins" ${PROJECT_IS_TOP_LEVEL})
if(EINHEIT_PLUGIN_BUILD_EXAMPLES)
    # Here, not only in examples/: ctest reads the tests of the top-level build tree.
    enable_testing()
    add_subdirectory(examples)
endif()
