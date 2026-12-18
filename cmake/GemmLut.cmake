##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Helpers for lib/Runtime/CMakeLists.txt STEP 2b, which matches the wrap_gemm
# LUT tables (lib/Runtime/real/gemm_lut) against the SDK being built with.
# lib/Runtime/real/gemm_lut/scripts/gemm_lut.py computes the same stamp and
# hash; keep the two in step.

# The hipBLASLt stamp of the SDK at <root>, as the runtime reads it:
# hipblasLtGetVersion is MAJOR * 100000 + MINOR * 100 + PATCH and
# hipblasLtGetGitRevision is the stringized HIPBLASLT_VERSION_TWEAK. Both are
# empty when <root> has no hipblaslt-version.h.
function(gemm_lut_sdk_stamp root out_version out_revision)
    set(_header "${root}/include/hipblaslt-version.h")
    set(_version "")
    set(_revision "")
    if(EXISTS "${_header}")
        file(STRINGS "${_header}" _lines
            REGEX "^#define HIPBLASLT_VERSION_(MAJOR|MINOR|PATCH|TWEAK) ")
        foreach(_line IN LISTS _lines)
            if(_line MATCHES "^#define HIPBLASLT_VERSION_([A-Z]+) +([^ ]+)")
                set(_${CMAKE_MATCH_1} "${CMAKE_MATCH_2}")
            endif()
        endforeach()
        if(DEFINED _MAJOR AND DEFINED _MINOR AND DEFINED _PATCH AND DEFINED _TWEAK)
            math(EXPR _version "${_MAJOR} * 100000 + ${_MINOR} * 100 + ${_PATCH}")
            set(_revision "${_TWEAK}")
        endif()
    endif()
    set(${out_version} "${_version}" PARENT_SCOPE)
    set(${out_revision} "${_revision}" PARENT_SCOPE)
endfunction()

# The SHA-256 of <arch>'s Tensile library in the SDK at <root>: the files
# directly in hipblaslt/library/<arch>/ (bin/ on Windows, lib/ on Linux) named
# TensileLibrary* or TensileLiteLibrary*, i.e. the GEMM kernels and the
# library logic that numbers the solutions. Each such file contributes the
# line "<name> <sha256>\n", in byte order of the names. The helper kernels of
# Kernels.so-*, the extension ops and the transform kernels are left out.
# Empty when the SDK has no such files for <arch>.
function(gemm_lut_tensile_hash root arch out_hash)
    set(_hash "")
    foreach(_dir "${root}/bin/hipblaslt/library/${arch}"
                 "${root}/lib/hipblaslt/library/${arch}")
        if(NOT IS_DIRECTORY "${_dir}")
            continue()
        endif()
        file(GLOB _files LIST_DIRECTORIES false RELATIVE "${_dir}"
            "${_dir}/TensileLibrary*" "${_dir}/TensileLiteLibrary*")
        if(NOT _files)
            continue()
        endif()
        list(SORT _files COMPARE STRING CASE SENSITIVE)
        set(_manifest "")
        foreach(_file IN LISTS _files)
            file(SHA256 "${_dir}/${_file}" _file_hash)
            string(APPEND _manifest "${_file} ${_file_hash}\n")
        endforeach()
        string(SHA256 _hash "${_manifest}")
        break()
    endforeach()
    set(${out_hash} "${_hash}" PARENT_SCOPE)
endfunction()
