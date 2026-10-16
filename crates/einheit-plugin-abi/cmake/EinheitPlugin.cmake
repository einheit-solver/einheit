# einheit_add_plugin(<name> [CXX] SOURCES <source>... [INSTALL_DESTINATION <dir>])
#
# Build the plugin library <name>: a MODULE library (loaded by Einheit, never linked against) whose
# only exported symbol is einheit_plugin_entry. Hidden visibility is not enough for that: a C++
# standard library declares its own namespace with default visibility, so the templates a plugin
# instantiates from it would be exported too. The linker is told the one symbol to export. It links einheit::plugin_c, or with CXX
# einheit::plugin_cxx. The file is named <name> plus the platform's shared-library suffix (.so,
# .dylib, .dll), the suffix Einheit looks for in a plugin directory. With INSTALL_DESTINATION it is
# installed there.
include_guard(GLOBAL)

function(einheit_add_plugin name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "CXX" "INSTALL_DESTINATION" "SOURCES")
    if(arg_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "einheit_add_plugin(${name}): unknown arguments: ${arg_UNPARSED_ARGUMENTS}")
    endif()
    if(NOT arg_SOURCES)
        message(FATAL_ERROR "einheit_add_plugin(${name}): SOURCES is required")
    endif()

    add_library(${name} MODULE ${arg_SOURCES})
    if(arg_CXX)
        target_link_libraries(${name} PRIVATE einheit::plugin_cxx)
    else()
        target_link_libraries(${name} PRIVATE einheit::plugin_c)
    endif()
    set_target_properties(${name} PROPERTIES
        C_EXTENSIONS OFF
        CXX_EXTENSIONS OFF
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        PREFIX ""
        SUFFIX "${CMAKE_SHARED_LIBRARY_SUFFIX}")
    if(APPLE)
        target_link_options(${name} PRIVATE "LINKER:-exported_symbol,_einheit_plugin_entry")
    elseif(NOT WIN32)
        # On Windows only the entry is marked dllexport, which already exports nothing else.
        set(version_script "${CMAKE_CURRENT_BINARY_DIR}/${name}-exports.map")
        file(CONFIGURE OUTPUT "${version_script}"
            CONTENT "{\n  global: einheit_plugin_entry;\n  local: *;\n};\n")
        target_link_options(${name} PRIVATE "LINKER:--version-script=${version_script}")
        set_property(TARGET ${name} APPEND PROPERTY LINK_DEPENDS "${version_script}")
    endif()

    if(arg_INSTALL_DESTINATION)
        install(TARGETS ${name}
            LIBRARY DESTINATION "${arg_INSTALL_DESTINATION}"
            RUNTIME DESTINATION "${arg_INSTALL_DESTINATION}")
    endif()
endfunction()
