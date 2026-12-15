# Copyright 2026 Citra Emulator Project / Azahar Emulator Project
# Licensed under GPLv2 or any later version
# Refer to the misc/licenses/gplv2.txt file included.

if (NOT DEFINED APP_BUNDLE OR NOT DEFINED DEST_BUNDLE)
    message(FATAL_ERROR "BundleNativeApp.cmake requires APP_BUNDLE and DEST_BUNDLE.")
endif()
if (NOT DEFINED EXEC_NAME OR EXEC_NAME STREQUAL "")
    message(FATAL_ERROR "EXEC_NAME must be set")
endif()

set(_exec_path "${APP_BUNDLE}/Contents/MacOS/${EXEC_NAME}")
if (NOT EXISTS "${_exec_path}")
    message(FATAL_ERROR "Expected bundle executable not found: ${_exec_path}")
endif()

set(_frameworks_dir "${APP_BUNDLE}/Contents/Frameworks")

execute_process(
    COMMAND otool -L "${_exec_path}"
    OUTPUT_VARIABLE _otool_out
    RESULT_VARIABLE _otool_res
)
if (NOT _otool_res EQUAL 0)
    message(FATAL_ERROR "otool -L failed on ${_exec_path}")
endif()

string(REPLACE "\n" ";" _otool_lines "${_otool_out}")
set(_rpath_added OFF)

function(_ensure_rpath)
    if (_rpath_added)
        return()
    endif()
    execute_process(
        COMMAND otool -l "${_exec_path}"
        OUTPUT_VARIABLE _load_cmds
        RESULT_VARIABLE _lc_res
    )
    if (_lc_res EQUAL 0 AND NOT _load_cmds MATCHES "@executable_path/../Frameworks")
        execute_process(
            COMMAND install_name_tool -add_rpath "@executable_path/../Frameworks" "${_exec_path}"
            RESULT_VARIABLE _rpath_res
        )
        if (NOT _rpath_res EQUAL 0)
            message(FATAL_ERROR "Failed to add @executable_path/../Frameworks rpath to ${_exec_path}")
        endif()
    endif()
    set(_rpath_added ON PARENT_SCOPE)
endfunction()

foreach(_line IN LISTS _otool_lines)
    string(STRIP "${_line}" _trimmed)
    if (_trimmed MATCHES "^([^ ]+) \\(compatibility version ")
        set(_dep "${CMAKE_MATCH_1}")
        if (_dep STREQUAL "${_exec_path}")
            continue()
        endif()
        if (_dep MATCHES "^/System/Library/" OR _dep MATCHES "^/usr/lib/")
            continue()
        endif()

        get_filename_component(_dep_name "${_dep}" NAME)
        set(_src_lib "")

        if (_dep MATCHES "^@rpath/")
            # Leave Apple dyld shared cache Swift shims untouched; resolve non-system @rpath libs
            # (such as MoltenVK) from EXTRA_LIB_DIRS.
            foreach(_dir IN LISTS EXTRA_LIB_DIRS)
                if (EXISTS "${_dir}/${_dep_name}")
                    set(_src_lib "${_dir}/${_dep_name}")
                    break()
                endif()
            endforeach()
            if (NOT _src_lib AND _dep_name STREQUAL "libMoltenVK.dylib" AND MOLTENVK_LIBRARY AND EXISTS "${MOLTENVK_LIBRARY}")
                set(_src_lib "${MOLTENVK_LIBRARY}")
            endif()
        elseif (NOT _dep MATCHES "^@")
            if (EXISTS "${_dep}")
                set(_src_lib "${_dep}")
            endif()
        endif()

        if (_src_lib)
            file(MAKE_DIRECTORY "${_frameworks_dir}")
            _ensure_rpath()
            set(_bundled_lib "${_frameworks_dir}/${_dep_name}")
            execute_process(
                COMMAND /usr/bin/ditto "${_src_lib}" "${_bundled_lib}"
                RESULT_VARIABLE _cp_res
            )
            if (NOT _cp_res EQUAL 0)
                message(FATAL_ERROR "Failed copying ${_src_lib} into ${_frameworks_dir}")
            endif()
            execute_process(
                COMMAND install_name_tool -id "@rpath/${_dep_name}" "${_bundled_lib}"
                RESULT_VARIABLE _id_res
            )
            if (NOT _id_res EQUAL 0)
                message(FATAL_ERROR "install_name_tool -id failed on ${_bundled_lib}")
            endif()
            execute_process(
                COMMAND install_name_tool -change "${_dep}" "@rpath/${_dep_name}" "${_exec_path}"
                RESULT_VARIABLE _chg_res
            )
            if (NOT _chg_res EQUAL 0)
                message(FATAL_ERROR "install_name_tool -change failed for ${_dep}")
            endif()
        endif()
    endif()
endforeach()

# Rewrite any non-system intra-framework references (e.g. libssl -> libcrypto) cleanly.
file(GLOB _bundled_dylibs "${_frameworks_dir}/*.dylib")
foreach(_dylib IN LISTS _bundled_dylibs)
    execute_process(
        COMMAND otool -L "${_dylib}"
        OUTPUT_VARIABLE _dl_out
        RESULT_VARIABLE _dl_res
    )
    if (NOT _dl_res EQUAL 0)
        continue()
    endif()
    string(REPLACE "\n" ";" _dl_lines "${_dl_out}")
    foreach(_dl_line IN LISTS _dl_lines)
        string(STRIP "${_dl_line}" _dl_trimmed)
        if (_dl_trimmed MATCHES "^([^ ]+) \\(compatibility version ")
            set(_dl_dep "${CMAKE_MATCH_1}")
            if (_dl_dep MATCHES "^/System/Library/" OR _dl_dep MATCHES "^/usr/lib/" OR _dl_dep MATCHES "^@")
                continue()
            endif()
            get_filename_component(_dl_dep_name "${_dl_dep}" NAME)
            if (EXISTS "${_frameworks_dir}/${_dl_dep_name}")
                execute_process(
                    COMMAND install_name_tool -change "${_dl_dep}" "@rpath/${_dl_dep_name}" "${_dylib}"
                    RESULT_VARIABLE _dl_chg_res
                )
                if (NOT _dl_chg_res EQUAL 0)
                    message(FATAL_ERROR "install_name_tool -change failed on ${_dylib}")
                endif()
            endif()
        endif()
    endforeach()
endforeach()

# Sign the build-tree app bundle first, then mirror cleanly into build/bundle and sign again.
execute_process(
    COMMAND codesign --force --deep -s - "${APP_BUNDLE}"
    RESULT_VARIABLE _sign_src_res
)
if (NOT _sign_src_res EQUAL 0)
    message(FATAL_ERROR "codesign failed on ${APP_BUNDLE}")
endif()

get_filename_component(_dest_parent "${DEST_BUNDLE}" DIRECTORY)
file(MAKE_DIRECTORY "${_dest_parent}")
file(REMOVE_RECURSE "${DEST_BUNDLE}")
execute_process(
    COMMAND /usr/bin/ditto "${APP_BUNDLE}" "${DEST_BUNDLE}"
    RESULT_VARIABLE _ditto_res
)
if (NOT _ditto_res EQUAL 0)
    message(FATAL_ERROR "Failed copying bundle to ${DEST_BUNDLE}")
endif()

execute_process(
    COMMAND codesign --force --deep -s - "${DEST_BUNDLE}"
    RESULT_VARIABLE _sign_dest_res
)
if (NOT _sign_dest_res EQUAL 0)
    message(FATAL_ERROR "codesign failed on ${DEST_BUNDLE}")
endif()
