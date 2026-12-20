# Copyright 2026 Citra Emulator Project / Azahar Emulator Project
# Licensed under GPLv2 or any later version
# Refer to the misc/licenses/gplv2.txt file included.

set(FUJI_BRIDGE_MM_SRCS
    FujiApplets.mm
    FujiBridge.mm
    FujiEmuWindow.mm
    FujiGameController.mm
    FujiLibraryScanner.mm
)

set_source_files_properties(${FUJI_BRIDGE_MM_SRCS} PROPERTIES
    COMPILE_FLAGS "-fobjc-arc"
    SKIP_PRECOMPILE_HEADERS ON
)

add_library(fuji_bridge STATIC EXCLUDE_FROM_ALL
    FujiApplets.h
    FujiBridge.h
    FujiBridgeInternal.h
    FujiEmuWindow.h
    FujiGameController.h
    ${FUJI_BRIDGE_MM_SRCS}
)

target_link_libraries(fuji_bridge PRIVATE
    citra_common
    citra_core
    video_core
    audio_core
    input_common
    Boost::boost
    Threads::Threads
    fmt
    ${PLATFORM_LIBRARIES}
)

if (ENABLE_SDL2)
    target_link_libraries(fuji_bridge PRIVATE SDL2::SDL2)
    target_compile_definitions(fuji_bridge PRIVATE HAVE_SDL2)
endif()

add_library(fuji_swift STATIC EXCLUDE_FROM_ALL
    Swift/AppletSheetsView.swift
    Swift/AzaharFujiApp.swift
    Swift/ControllerSettingsView.swift
    Swift/GameInspectorSheet.swift
    Swift/GameSessionStore.swift
    Swift/GameViewportView.swift
    Swift/LibraryView.swift
    Swift/LocalizationStore.swift
    Swift/MetalGameView.swift
    Swift/SettingsStore.swift
    Swift/SettingsView.swift
    Swift/ViewState.swift
)

set_target_properties(fuji_swift PROPERTIES
    INTERPROCEDURAL_OPTIMIZATION OFF
    Swift_LANGUAGE_VERSION 6
    Swift_MODULE_NAME "AzaharFuji"
)

target_compile_options(fuji_swift PRIVATE
    "$<$<COMPILE_LANGUAGE:Swift>:SHELL:-target ${CMAKE_SYSTEM_PROCESSOR}-apple-macosx15.0>"
    "$<$<COMPILE_LANGUAGE:Swift>:SHELL:-import-objc-header \"${CMAKE_CURRENT_SOURCE_DIR}/FujiBridge.h\">"
    "$<$<COMPILE_LANGUAGE:Swift>:-I${CMAKE_CURRENT_SOURCE_DIR}>"
)

set(NATIVE_APP_ICON "${PROJECT_SOURCE_DIR}/dist/apple/azahar_fuji.icns")
set_source_files_properties("${NATIVE_APP_ICON}" PROPERTIES
    MACOSX_PACKAGE_LOCATION "Resources"
)

add_executable(azahar_fuji_native MACOSX_BUNDLE
    FujiEntryPlaceholder.cpp
    "${NATIVE_APP_ICON}"
)

include(GenerateBuildInfo)
set(SRC_DIR "${PROJECT_SOURCE_DIR}")
generate_build_info()

set_target_properties(azahar_fuji_native PROPERTIES
    OUTPUT_NAME "Azahar Fuji"
    MACOSX_BUNDLE TRUE
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist.in"
    MACOSX_BUNDLE_BUNDLE_NAME "Azahar Fuji"
    MACOSX_BUNDLE_GUI_IDENTIFIER "io.github.azahar-fuji.native"
    MACOSX_BUNDLE_BUNDLE_VERSION "${BUILD_VERSION}"
    MACOSX_BUNDLE_SHORT_VERSION_STRING "${BUILD_FULLNAME}"
    MACOSX_BUNDLE_LONG_VERSION_STRING "${BUILD_FULLNAME}"
    MACOSX_BUNDLE_INFO_STRING "Azahar Fuji ${BUILD_FULLNAME}"
    MACOSX_BUNDLE_COPYRIGHT "Copyright © Azahar Fuji / Azahar / Citra Contributors (GPLv3+)"
    MACOSX_BUNDLE_ICON_FILE "azahar_fuji.icns"
    INTERPROCEDURAL_OPTIMIZATION OFF
    SKIP_PRECOMPILE_HEADERS ON
    LINKER_LANGUAGE CXX
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "@executable_path/../Frameworks"
)

target_compile_options(azahar_fuji_native PRIVATE
    "$<$<COMPILE_LANGUAGE:C,CXX,OBJC,OBJCXX>:-mmacosx-version-min=15.0>"
)
target_link_options(azahar_fuji_native PRIVATE "-mmacosx-version-min=15.0")

execute_process(
    COMMAND xcrun --show-sdk-path
    OUTPUT_VARIABLE _azahar_macos_sdk_path
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if (_azahar_macos_sdk_path AND EXISTS "${_azahar_macos_sdk_path}/usr/lib/swift")
    target_link_directories(azahar_fuji_native PRIVATE "${_azahar_macos_sdk_path}/usr/lib/swift")
endif()
if (EXISTS "/usr/lib/swift")
    target_link_directories(azahar_fuji_native PRIVATE "/usr/lib/swift")
endif()

target_link_libraries(azahar_fuji_native PRIVATE
    "-Wl,-force_load,$<TARGET_FILE:fuji_swift>"
    fuji_swift
    fuji_bridge
    "-framework AppKit"
    "-framework SwiftUI"
    "-framework QuartzCore"
    "-framework UniformTypeIdentifiers"
    "-framework Metal"
    "-framework GameController"
    "-framework CoreHaptics"
)

set(_native_extra_lib_dirs "")
if (MOLTENVK_LIBRARY)
    get_filename_component(_mvk_dir "${MOLTENVK_LIBRARY}" DIRECTORY)
    list(APPEND _native_extra_lib_dirs "${_mvk_dir}")
endif()

add_custom_command(TARGET azahar_fuji_native POST_BUILD
    COMMAND ${CMAKE_COMMAND}
        "-DAPP_BUNDLE=$<TARGET_BUNDLE_DIR:azahar_fuji_native>"
        "-DDEST_BUNDLE=${CMAKE_BINARY_DIR}/bundle/Azahar Fuji.app"
        "-DEXEC_NAME=Azahar Fuji"
        "-DMOLTENVK_LIBRARY=${MOLTENVK_LIBRARY}"
        "-DEXTRA_LIB_DIRS=${_native_extra_lib_dirs}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/BundleNativeApp.cmake"
    COMMENT "Bundling dynamic libraries and signing Azahar Fuji.app"
    VERBATIM
)
