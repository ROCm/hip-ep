##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##
include(FetchContent)

# Parse cmake/deps.txt into DEP_URL_<name>, DEP_HASH_<name>, and
# DEP_SHA256_<name>. Each row is `name;url;revision[;archive_sha256]`.
# file(STRINGS) preserves embedded semicolons for POP_FRONT.
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/deps.txt" _HIPDNN_DEPS_LIST)
foreach(_dep IN LISTS _HIPDNN_DEPS_LIST)
  if(_dep MATCHES "^#" OR _dep STREQUAL "")
    continue()
  endif()
  list(POP_FRONT _dep _dep_name _dep_url _dep_revision)
  set(DEP_URL_${_dep_name} "${_dep_url}")
  set(DEP_HASH_${_dep_name} "${_dep_revision}")
  set(DEP_SHA256_${_dep_name} "${_dep}")
endforeach()

# Optional download cache and GitHub authentication for the pinned archives.
#
# HIPDNN_EP_DOWNLOAD_CACHE names a directory that outlives the build tree, so a
# machine that builds repeatedly downloads each pinned archive once. GITHUB_TOKEN
# makes GitHub source-archive downloads authenticated: anonymous requests from a
# shared egress address are rate limited (HTTP 429), authenticated ones have
# their own quota. With neither set, downloads behave as before.
set(HIPDNN_EP_DOWNLOAD_CACHE "$ENV{HIPDNN_EP_DOWNLOAD_CACHE}" CACHE PATH
    "Directory that keeps downloaded dependency archives across build trees")
if(HIPDNN_EP_DOWNLOAD_CACHE)
  get_filename_component(HIPDNN_EP_DOWNLOAD_CACHE
    "${HIPDNN_EP_DOWNLOAD_CACHE}" ABSOLUTE)
endif()

# Download <url> to <dest> through a temporary file, so an interrupted download
# never leaves a truncated file where a later configure would take it as done.
# The lock keeps configures that share a download cache off the same temporary
# file. A rate limit (HTTP 429 or 403), a server error or a network error is
# retried after a growing pause; any other HTTP error, such as a wrong URL,
# fails at once. ERROR_HINT is appended to the message of a failed download.
function(_hipdnn_download url dest)
  cmake_parse_arguments(PARSE_ARGV 2 _dl "SHOW_PROGRESS" "ERROR_HINT" "HTTPHEADER")
  get_filename_component(_dir "${dest}" DIRECTORY)
  file(MAKE_DIRECTORY "${_dir}")
  file(LOCK "${dest}.lock" GUARD FUNCTION)
  if(EXISTS "${dest}")
    return()
  endif()
  set(_tmp "${dest}.part")
  set(_headers "")
  foreach(_h IN LISTS _dl_HTTPHEADER)
    list(APPEND _headers HTTPHEADER "${_h}")
  endforeach()
  set(_progress "")
  if(_dl_SHOW_PROGRESS)
    set(_progress SHOW_PROGRESS)
  endif()
  # The pause in seconds after each failed attempt; the last one gives up.
  foreach(_pause IN ITEMS 10 30 60 0)
    # Never print _log: it holds the request headers, and so the token.
    file(DOWNLOAD "${url}" "${_tmp}" ${_headers} ${_progress}
         STATUS _status LOG _log)
    list(GET _status 0 _code)
    if(_code EQUAL 0)
      file(RENAME "${_tmp}" "${dest}")
      return()
    endif()
    file(REMOVE "${_tmp}")
    list(GET _status 1 _reason)
    # STATUS reports every HTTP error alike; only the log has the HTTP code.
    set(_http "")
    if(_log MATCHES "returned error: ([0-9]+)")
      set(_http "${CMAKE_MATCH_1}")
      set(_reason "HTTP ${_http}")
    endif()
    if(_pause EQUAL 0 OR (_http AND NOT _http MATCHES "^(403|408|429|5[0-9][0-9])$"))
      break()
    endif()
    message(STATUS "Download of ${url} failed (${_reason}); retrying in ${_pause} s")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep ${_pause})
  endforeach()
  message(FATAL_ERROR "Download of ${url} failed: ${_reason}. ${_dl_ERROR_HINT}")
endfunction()

# Sets <out_var> to a repository base URL such that
# "${<out_var>}/archive/<ref>.tar.gz" fetches <ref> of <repo_url>, the URL form
# the archive-based FetchContent_Declare calls (ours and rocmlirTriton's) build.
# When a cache or a token is available the archive is downloaded here, through
# the authenticated REST tarball endpoint when GITHUB_TOKEN is set, and
# <out_var> becomes the local directory that holds it. That is a plain path, not
# a file:// URL: CMake strips "file://" and would look for "/C:/..." on Windows.
# Only a full commit hash is kept in HIPDNN_EP_DOWNLOAD_CACHE: a branch or tag can
# move, so it is downloaded into the build tree instead.
function(hipdnn_github_archive_base repo_url ref out_var)
  string(REGEX REPLACE "\\.git$" "" _repo "${repo_url}")
  set(_token "$ENV{GITHUB_TOKEN}")
  if(NOT _repo MATCHES "^https://github\\.com/([^/]+)/([^/]+)$"
     OR (NOT HIPDNN_EP_DOWNLOAD_CACHE AND NOT _token))
    set(${out_var} "${_repo}" PARENT_SCOPE)
    return()
  endif()
  set(_owner "${CMAKE_MATCH_1}")
  set(_name "${CMAKE_MATCH_2}")
  string(LENGTH "${ref}" _ref_len)
  if(HIPDNN_EP_DOWNLOAD_CACHE AND ref MATCHES "^[0-9a-f]+$" AND _ref_len EQUAL 40)
    set(_root "${HIPDNN_EP_DOWNLOAD_CACHE}")
  else()
    set(_root "${CMAKE_BINARY_DIR}/_downloads")
  endif()
  set(_base "${_root}/github.com/${_owner}/${_name}")
  set(_archive "${_base}/archive/${ref}.tar.gz")
  if(NOT EXISTS "${_archive}")
    if(_token)
      message(STATUS "Downloading ${_owner}/${_name}@${ref} (authenticated)")
      _hipdnn_download(
        "https://api.github.com/repos/${_owner}/${_name}/tarball/${ref}"
        "${_archive}"
        HTTPHEADER "Authorization: Bearer ${_token}"
                   "Accept: application/vnd.github+json")
    else()
      message(STATUS "Downloading ${_owner}/${_name}@${ref}")
      _hipdnn_download("${_repo}/archive/${ref}.tar.gz" "${_archive}")
    endif()
  else()
    message(STATUS "Using cached ${_archive}")
  endif()
  file(TO_CMAKE_PATH "${_base}" _base)
  set(${out_var} "${_base}" PARENT_SCOPE)
endfunction()

# hip-ep uses none of the ROCm runner, and leaving it on breaks the configure:
# rocMLIR then adds mlir/utils/performance, which needs amd_arch_db from the
# mlir/test tree disabled below. FORCE, ahead of every add_subdirectory, because
# rocMLIR sets this with a plain `set(... CACHE ...)` -- a no-op only if the
# entry exists, so without this the outcome depends on subproject order.
if(ENABLE_ROCMLIRTRITON)
  set(MLIR_ENABLE_ROCM_RUNNER OFF CACHE BOOL "" FORCE)
endif()

# Local patches applied to the fetched rocmlirTriton checkout, each temporary
# until upstreamed and the rocmlirtriton pin is bumped:
#   - rocmlirTriton-use-external-LLVM.patch: skip its in-tree LLVM build when
#     this project already provides LLVM/MLIR (ROCMLIR_EXTERNAL_LLVM path in
#     rocmlirTriton's cmake/triton.cmake).
#   - rocmlirTriton-fix-header-dependencies.patch: add the missing MIGraphX
#     tablegen DEPENDS and propagate rock/Triton INTERFACE include dirs so
#     out-of-tree consumers (hip-rocmlir-compiler) build without a downstream
#     tablegen collector or include-dir export.
#   - rocmlirTriton-pin-commits.patch: fetch the LLVM, Triton and
#     triton_amd_codegen LLVM archives by any ref, so deps.txt can pin commits
#     instead of following the branch tips.
#
# We do NOT use FetchContent's PATCH_COMMAND: its populate sub-build re-runs the
# patch step on every reconfigure (not just on first clone), and `git apply` is
# not idempotent, so the second configure fails with "patch does not apply".
# Instead we apply the patches ourselves via this helper right after populate.
#
# The patches are a cumulative series: each is generated on top of the previous
# one and several edit the same file (cmake/triton.cmake) in the same region.
# That means an intermediate patch can no longer be reverse-checked once a later
# one is applied (the later patch changed the context its reverse expects), so
# per-patch reverse-checking is not a reliable "already applied?" test. We
# instead reverse-check ONLY the last patch: nothing is applied on top of it, so
# its reverse-check is stable. If the last patch is present the whole series is
# applied and we skip; otherwise we (re)apply the series from a pristine tree.
set(_rocmlirtriton_patches
    "${CMAKE_CURRENT_LIST_DIR}/rocmlirTriton-use-external-LLVM.patch"
    "${CMAKE_CURRENT_LIST_DIR}/rocmlirTriton-fix-header-dependencies.patch"
    "${CMAKE_CURRENT_LIST_DIR}/rocmlirTriton-pin-commits.patch")
set(_rocmlirtriton_patches_abs "")
foreach(_p IN LISTS _rocmlirtriton_patches)
  get_filename_component(_p "${_p}" ABSOLUTE)
  list(APPEND _rocmlirtriton_patches_abs "${_p}")
endforeach()

function(_apply_rocmlirtriton_patch src_dir)
  find_package(Git QUIET REQUIRED)

  # Already applied? Reverse-check only the last patch in the series (see the
  # note above the patch list). --ignore-whitespace tolerates the CRLF vs LF
  # mismatch a core.autocrlf checkout introduces on Windows.
  list(GET _rocmlirtriton_patches_abs -1 _last_patch)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" apply --reverse --check --ignore-whitespace "${_last_patch}"
    WORKING_DIRECTORY "${src_dir}"
    RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
  if(_rc EQUAL 0)
    return()
  endif()

  # Not (fully) applied. Restore the tree to pristine first so the series
  # applies cleanly even from a partially-patched state; this only runs on the
  # cold path (first configure or after a manual reset), so it adds no
  # steady-state reconfigure churn.
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" checkout -- .
    WORKING_DIRECTORY "${src_dir}"
    RESULT_VARIABLE _rc)
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "Failed to restore ${src_dir} before patching")
  endif()

  foreach(_patch IN LISTS _rocmlirtriton_patches_abs)
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply "${_patch}"
      WORKING_DIRECTORY "${src_dir}"
      RESULT_VARIABLE _rc)
    if(NOT _rc EQUAL 0)
      message(FATAL_ERROR "Failed to apply ${_patch} in ${src_dir}")
    endif()
  endforeach()
endfunction()

# ===========================================================================
# Toolchain deps, resolved first so the EP section below and the top-level
# CMakeLists.txt reuse the same targets. find_package wins when a prefix is
# present (prebuilt locally, or CI's source-built install); the from-source
# fallback only fires in a fresh tree with nothing installed.
# ===========================================================================

# TheRock ROCm SDK (real builds only -- mock has no GPU/HIP, so it neither
# needs the SDK nor should pollute CMAKE_PREFIX_PATH with it). Explicit path
# first, then auto-download fallback.
#
# THEROCK_DIST points to a TheRock ROCm SDK install and can be set via:
#   1. CMake cache variable: -DTHEROCK_DIST=/path/to/therock
#   2. Environment variable:  THEROCK_DIST=/path/to/therock
#   3. Auto-downloaded from the pinned TheRock release when neither is set.
#      The download lands in <build>/_therock and is replaced when the pin in
#      cmake/deps.txt changes.
# The resolved path is added to CMAKE_PREFIX_PATH so find_package(hip) finds it.
if(NOT BUILD_MOCK_RUNTIME)
  set(THEROCK_DIST "" CACHE PATH "TheRock ROCm SDK distribution path")
  set(_therock_root "${CMAKE_BINARY_DIR}/_therock")
  set(_therock_dist_resolved "${THEROCK_DIST}")
  if(_therock_dist_resolved)
    string(STRIP "${_therock_dist_resolved}" _therock_dist_resolved)
  elseif(DEFINED ENV{THEROCK_DIST})
    string(STRIP "$ENV{THEROCK_DIST}" _therock_dist_resolved)
  endif()
  # The auto-download caches its own path in THEROCK_DIST; re-check that copy
  # against the pin instead of treating it as a user-provided SDK.
  if(_therock_dist_resolved STREQUAL _therock_root)
    set(_therock_dist_resolved "")
  endif()
  if(_therock_dist_resolved AND NOT EXISTS "${_therock_dist_resolved}/bin")
    message(WARNING
      "THEROCK_DIST is set to '${_therock_dist_resolved}' but bin/ is missing; "
      "falling back to auto-download under the build tree.")
    set(_therock_dist_resolved "")
  endif()
  if(_therock_dist_resolved)
    set(THEROCK_DIST "${_therock_dist_resolved}"
        CACHE PATH "TheRock ROCm SDK distribution path" FORCE)
  else()
    if(WIN32)
      set(_therock_base "${DEP_HASH_therock_windows}")
      set(_therock_url "${DEP_URL_therock_windows}/${_therock_base}.tar.gz")
    else()
      set(_therock_base "${DEP_HASH_therock_linux}")
      set(_therock_url "${DEP_URL_therock_linux}/${_therock_base}.tar.gz")
    endif()
    set(_therock_stamp "${_therock_root}/.hip-ep-therock-pin")
    set(_therock_have "")
    if(EXISTS "${_therock_stamp}")
      file(READ "${_therock_stamp}" _therock_have)
      string(STRIP "${_therock_have}" _therock_have)
    endif()
    if(EXISTS "${_therock_root}/bin" AND NOT _therock_have STREQUAL _therock_base)
      message(STATUS "TheRock SDK in ${_therock_root} is not ${_therock_base} "
        "(found '${_therock_have}'); replacing it")
      file(REMOVE_RECURSE "${_therock_root}")
      if(_therock_have)
        file(REMOVE "${CMAKE_BINARY_DIR}/${_therock_have}.tar.gz")
      endif()
      # The HIP compiler ships inside the SDK at the same path, so CMake would
      # keep the old clang's version and implicit include/link dirs. Dropping
      # the cached detection makes enable_language(HIP) probe the new one.
      file(REMOVE "${CMAKE_PLATFORM_INFO_DIR}/CMakeHIPCompiler.cmake")
    endif()
    if(NOT EXISTS "${_therock_root}/bin")
      if(WIN32)
        set(_therock_windows_archs gfx1150 gfx1151 gfx1152 gfx1153 gfx11-generic gfx1170 gfx11-7-generic gfx12-generic)
        foreach(_arch IN LISTS HIP_ARCHITECTURES)
          if(NOT _arch IN_LIST _therock_windows_archs)
            message(FATAL_ERROR
              "HIP_ARCHITECTURES has '${_arch}', which the pinned TheRock "
              "bundle (${_therock_windows_archs}) does not cover. Provide "
              "your own SDK with -DTHEROCK_DIST=/path/to/therock.")
          endif()
        endforeach()
      endif()
      # The archive name pins the SDK build, so a download cache can keep it
      # for every later build tree.
      if(HIPDNN_EP_DOWNLOAD_CACHE)
        set(_therock_tgz_dir "${HIPDNN_EP_DOWNLOAD_CACHE}/therock")
      else()
        set(_therock_tgz_dir "${CMAKE_BINARY_DIR}")
      endif()
      set(_therock_tgz "${_therock_tgz_dir}/${_therock_base}.tar.gz")
      if(NOT EXISTS "${_therock_tgz}")
        message(STATUS "THEROCK_DIST not provided; downloading ${_therock_url}")
        _hipdnn_download("${_therock_url}" "${_therock_tgz}" SHOW_PROGRESS
          ERROR_HINT "Set -DTHEROCK_DIST=/path/to/therock to use a local SDK instead.")
      else()
        message(STATUS "Using cached ${_therock_tgz}")
      endif()
      file(MAKE_DIRECTORY "${_therock_root}")
      message(STATUS "Extracting TheRock SDK into ${_therock_root} ...")
      # tar (ships with Windows 10+/Linux) flattens the single top-level dir;
      # file(ARCHIVE_EXTRACT) has no --strip-components. Pass the archive as a
      # relative basename with WORKING_DIRECTORY so the path carries no
      # drive-letter colon: GNU tar would otherwise read "D:\..." as a remote
      # "host:path" (the reason --force-local was here), and Windows bsdtar
      # rejects --force-local outright. The basename form needs neither and
      # works for both. -C takes an absolute path unaffected by this parsing.
      execute_process(
        COMMAND tar -xzf "${_therock_base}.tar.gz"
                -C "${_therock_root}" --strip-components=1
        WORKING_DIRECTORY "${_therock_tgz_dir}"
        RESULT_VARIABLE _therock_tar_rc)
      if(NOT _therock_tar_rc EQUAL 0)
        message(FATAL_ERROR "TheRock extraction failed (tar rc=${_therock_tar_rc}).")
      endif()
      file(WRITE "${_therock_stamp}" "${_therock_base}\n")
    endif()
    set(THEROCK_DIST "${_therock_root}"
        CACHE PATH "TheRock ROCm SDK distribution path" FORCE)
    message(STATUS "[onnx-hipdnn-ep] TheRock auto-downloaded into ${THEROCK_DIST}")
  endif()

  # Add to CMAKE_PREFIX_PATH so find_package(hip) resolves it -- single point
  # for both the explicitly-provided path and the auto-downloaded SDK.
  if(THEROCK_DIST)
    string(STRIP "${THEROCK_DIST}" THEROCK_DIST)
    message(STATUS "[onnx-hipdnn-ep] THEROCK_DIST: ${THEROCK_DIST}")
    list(APPEND CMAKE_PREFIX_PATH "${THEROCK_DIST}")
    list(APPEND CMAKE_PREFIX_PATH "${THEROCK_DIST}/lib/cmake")
  endif()
endif()

# cpptrace for crash backtraces (EP + compiler tools)
set(_saved_bsl_cpptrace ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
if(WIN32)
  set(CPPTRACE_UNWIND_WITH_WINAPI ON CACHE BOOL "" FORCE)
  set(CPPTRACE_UNWIND_WITH_DBGHELP OFF CACHE BOOL "" FORCE)
endif()
FetchContent_Declare(
  cpptrace
  GIT_REPOSITORY ${DEP_URL_cpptrace}
  GIT_TAG ${DEP_HASH_cpptrace}
)
FetchContent_MakeAvailable(cpptrace)
set(BUILD_SHARED_LIBS ${_saved_bsl_cpptrace})

# LLVM/MLIR/LLD resolution.
#
# Tier 1 (preferred): find_package against an installed prefix (a prebuilt
#   LLVM+MLIR+LLD, or CI's source-built install). HIPDNN_LLVM_EMBEDDED stays
#   unset, so the standard LLVM_*/MLIR_* consumer variables come from the
#   package configs.
# Tier 2 (fallback): build LLVM/MLIR/LLD from source as a FetchContent
#   subdirectory. Both ENABLE_ROCMLIRTRITON settings fetch deps.txt llvm_project
#   (ROCm/llvm-project at a pinned rmt-core commit). rocmlirTriton is cloned only
#   when RMT is on, and only for the Rock/Triton sources; its vendored
#   external/llvm-project is not built. No rocMLIR/Triton targets are built in
#   this step. The build tree has no consumable package config during
#   the same configure, so we set the consumer variables by hand and rely on the
#   in-tree-defined helper functions (mlir_tablegen, llvm_map_components_to_libnames,
#   add_mlir_dialect, ...). See llvm/docs/CMake.rst + the FOSDEM MLIR-dialect talk.
#
# The sticky HIPDNN_LLVM_EMBEDDED flag makes reconfigures of a from-source tree
# safe: morphizen's deps.cmake caches MLIR_DIR/LLVM_DIR pointing at the build
# tree, and a plain find_package(MLIR) on the next configure would then fail in
# the build-tree LLVMConfig includes -- so once embedded we skip find_package
# entirely and clear those stale cache entries.
if(HIPDNN_LLVM_EMBEDDED)
  unset(MLIR_DIR CACHE)
  unset(LLVM_DIR CACHE)
endif()

if(NOT HIPDNN_LLVM_EMBEDDED)
  find_package(MLIR CONFIG QUIET)
endif()

if(MLIR_FOUND AND NOT HIPDNN_LLVM_EMBEDDED)
  find_package(LLVM REQUIRED CONFIG)
else()
  # clang is built in-tree so a from-source bootstrap is fully self-contained:
  # lib/Runtime gets a version-matched clang for runtime bitcode with no
  # external dependency. lld is only needed for the opt-in native artifact
  # path (HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS) and for rocmlirTriton's LLD
  # package lookup. Kept identical to the CI LLVM build, aside from that lld
  # gate, so the prefix that CI caches (find_package path) and this fallback
  # produce equivalent toolsets.
  # rocMLIR/Triton needs the AMDGPU backend. When ENABLE_ROCMLIRTRITON is on,
  # the single in-tree LLVM must be a superset that satisfies both hip-ep and
  # rocmlirTriton (which is added as a subdirectory later and reuses these
  # targets instead of building its own LLVM). Assertions are left at the
  # build-type default (OFF for Release) to match the CI prebuilt LLVM prefix,
  # so the from-source and find_package paths produce equivalent toolsets.
  if(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS OR ENABLE_ROCMLIRTRITON)
    set(LLVM_ENABLE_PROJECTS "clang;mlir;lld" CACHE STRING "" FORCE)
  else()
    set(LLVM_ENABLE_PROJECTS "clang;mlir" CACHE STRING "" FORCE)
  endif()
  if(ENABLE_ROCMLIRTRITON)
    set(LLVM_TARGETS_TO_BUILD "X86;AMDGPU" CACHE STRING "" FORCE)
    # rocMLIR's Rock libraries link Triton targets and get registered into
    # MLIR's MLIRTargets install-export set; Triton targets are not in any
    # export set, so install(EXPORT MLIRTargets) errors at generate time.
    # Toolchain-only install disables MLIR's export machinery (this embedded
    # LLVM is consumed from the build tree, never installed), matching what
    # rocmlirTriton's own in-tree build sets.
    set(LLVM_INSTALL_TOOLCHAIN_ONLY ON CACHE BOOL "" FORCE)
  else()
    set(LLVM_TARGETS_TO_BUILD "X86" CACHE STRING "" FORCE)
  endif()
  set(LLVM_ENABLE_RTTI ON CACHE BOOL "" FORCE)
  set(LLVM_ENABLE_ZLIB OFF CACHE BOOL "" FORCE)
  set(LLVM_ENABLE_ZSTD OFF CACHE BOOL "" FORCE)
  # LLVM auto-enables DIA once it finds the DIA SDK, and DIASupport.h then pulls
  # atlbase.h from the ATL headers. ATL reaches cl.exe differently per generator:
  # MSBuild puts atlmfc/include on IncludePath itself, while Ninja takes it from
  # INCLUDE in the invoking shell -- so the same machine builds from source under
  # the Visual Studio generator and fails under Ninja. Nothing here reads PDBs,
  # so drop the dependency rather than constrain how the build is launched.
  set(LLVM_ENABLE_DIA_SDK OFF CACHE BOOL "" FORCE)
  set(LLVM_INCLUDE_TESTS OFF CACHE BOOL "" FORCE)
  set(LLVM_INCLUDE_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(LLVM_INCLUDE_BENCHMARKS OFF CACHE BOOL "" FORCE)
  set(LLVM_INSTALL_UTILS ON CACHE BOOL "" FORCE)  # FileCheck/not/count for LIT
  # The FetchContent name stays "llvm-project": morphizen's subtree redeclares
  # it and relies on first-populated-wins, and _deps/llvm-project-build is
  # referenced by name downstream. SOURCE_SUBDIR llvm selects the LLVM cmake
  # project; the repository root is not itself a buildable CMake project.
  # DEP_HASH_llvm_project is a commit. A shallow clone cannot check out a
  # commit and a full clone of llvm-project is far larger, so fetch the GitHub
  # source archive of that commit instead. The archive's files carry commit
  # times, so extract with the current time: otherwise a bump to an older
  # commit leaves sources older than their objects and they are not rebuilt.
  # rocmlirTriton, when enabled, is populated below and reuses this build; it
  # is not cloned here.
  string(REGEX REPLACE "\\.git$" "" _llvm_repo_url "${DEP_URL_llvm_project}")
  message(STATUS "LLVM/MLIR not found; building from ${_llvm_repo_url} commit ${DEP_HASH_llvm_project}")
  hipdnn_github_archive_base("${_llvm_repo_url}" "${DEP_HASH_llvm_project}"
                             _llvm_archive_base)
  FetchContent_Declare(llvm-project
    URL "${_llvm_archive_base}/archive/${DEP_HASH_llvm_project}.tar.gz"
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    SOURCE_SUBDIR llvm
    EXCLUDE_FROM_ALL)
  # Build the in-tree LLVM/MLIR/clang with hidden ELF visibility (source
  # hardening, scoped to the LLVM sub-build only). Defence-in-depth on top of
  # the per-shared-library version scripts: with default visibility the
  # statically-linked llvm:: symbols are exported into the global dynamic
  # symbol table, where ROCm's libamd_comgr.so binds its own (versioned
  # @LLVM_22.0) llvm:: references to our ABI-incompatible upstream-LLVM copy
  # and segfaults during its in-process device-code compile. Hidden visibility
  # keeps them out of .dynsym entirely. The presets are restored immediately
  # after so our own targets (the EP entry points etc.) keep default
  # visibility and export normally.
  set(_hipdnn_saved_cxx_visibility "${CMAKE_CXX_VISIBILITY_PRESET}")
  set(_hipdnn_saved_c_visibility "${CMAKE_C_VISIBILITY_PRESET}")
  set(_hipdnn_saved_inlines_hidden "${CMAKE_VISIBILITY_INLINES_HIDDEN}")
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_C_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
  FetchContent_MakeAvailable(llvm-project)
  # Restore. unset() when the original was empty -- CMake rejects an empty
  # string as a *_VISIBILITY_PRESET value ("unsupported value \"\"").
  if(_hipdnn_saved_cxx_visibility STREQUAL "")
    unset(CMAKE_CXX_VISIBILITY_PRESET)
  else()
    set(CMAKE_CXX_VISIBILITY_PRESET "${_hipdnn_saved_cxx_visibility}")
  endif()
  if(_hipdnn_saved_c_visibility STREQUAL "")
    unset(CMAKE_C_VISIBILITY_PRESET)
  else()
    set(CMAKE_C_VISIBILITY_PRESET "${_hipdnn_saved_c_visibility}")
  endif()
  if(_hipdnn_saved_inlines_hidden STREQUAL "")
    unset(CMAKE_VISIBILITY_INLINES_HIDDEN)
  else()
    set(CMAKE_VISIBILITY_INLINES_HIDDEN "${_hipdnn_saved_inlines_hidden}")
  endif()

  # Embedded (subdirectory) LLVM. Do NOT find_package the build tree: a
  # sub-build in the same configure has no consumable package config yet (its
  # LLVMConfig.cmake include()s exports that are not materialized during the
  # same run -- this is the canonical reason the "embedded" path skips
  # find_package; see llvm/docs/CMake.rst + FOSDEM MLIR-dialect talk). The
  # in-tree build already defined the MLIR/LLVM targets and the helper
  # functions (mlir_tablegen, llvm_map_components_to_libnames, add_mlir_dialect,
  # ...) globally, so downstream just needs the consumer variables set by hand.
  set(HIPDNN_LLVM_EMBEDDED ON CACHE BOOL "LLVM provided via FetchContent subdirectory" FORCE)
  set(LLVM_INCLUDE_DIRS
    "${llvm-project_SOURCE_DIR}/llvm/include"
    "${llvm-project_BINARY_DIR}/include" CACHE PATH "" FORCE)
  set(MLIR_INCLUDE_DIRS
    "${llvm-project_SOURCE_DIR}/mlir/include"
    "${llvm-project_BINARY_DIR}/tools/mlir/include" CACHE PATH "" FORCE)
  set(LLVM_CMAKE_DIR "${llvm-project_SOURCE_DIR}/llvm/cmake/modules" CACHE PATH "" FORCE)
  set(MLIR_CMAKE_DIR "${llvm-project_SOURCE_DIR}/mlir/cmake/modules" CACHE PATH "" FORCE)
  # Tool dirs so downstream find_program (e.g. lib/Runtime's llvm-link/opt
  # lookup) resolves against the in-tree LLVM build. clang is always built
  # in-tree, so lib/Runtime's runtime-bitcode step uses the version-matched
  # in-tree clang target. lld is included only when native artifacts or
  # rocmlirTriton are enabled.
  set(LLVM_BINARY_DIR "${llvm-project_BINARY_DIR}" CACHE PATH "" FORCE)
  set(LLVM_TOOLS_BINARY_DIR "${llvm-project_BINARY_DIR}/bin" CACHE PATH "" FORCE)
  # LLD headers (lld/Common/Driver.h) live in a separate source tree; the
  # prebuilt path gets them from the merged LLVM include prefix, but the
  # subdirectory layout keeps them under lld/include + the generated build dir.
  include_directories(SYSTEM
    "${llvm-project_SOURCE_DIR}/llvm/include"
    "${llvm-project_BINARY_DIR}/include"
    "${llvm-project_SOURCE_DIR}/mlir/include"
    "${llvm-project_BINARY_DIR}/tools/mlir/include"
    "${llvm-project_SOURCE_DIR}/lld/include"
    "${llvm-project_BINARY_DIR}/tools/lld/include")
endif()

# ===========================================================================
# rocmlirTriton (rocMLIR/Triton) in-tree targets. Only when ENABLE_ROCMLIRTRITON
# is on. rocmlirTriton reuses the LLVM/MLIR resolved above (its cmake/triton.cmake
# detects the already-defined MLIRSupport target and skips building its own
# LLVM), so it must be configured after LLVM is resolved. Its own triton.cmake
# sets up the MLIR CMake module path and includes (TableGen/AddMLIR/AddLLVM),
# so it does not need the top-level module setup that runs later.
#
# LLVM is the rmt-core fetch above, so this block is what clones rocmlirTriton.
# SOURCE_SUBDIR external makes MakeAvailable clone and patch without
# configuring rocMLIR/Triton. add_subdirectory then configures the targets.
# The SOURCE_DIR guard skips the patch on a reconfigure once the checkout
# exists, so the patch step does not re-run.
# ===========================================================================
if(ENABLE_ROCMLIRTRITON)
  # We link rocMLIR/Triton libraries directly and provide LLVM/MLIR ourselves,
  # so the fat archive (which also bundles a second copy of LLVM/MLIR) is both
  # unnecessary and harmful (duplicate symbols, ~4x binary size). Build the
  # ordinary per-target static libs instead and link the curated closure.
  set(BUILD_FAT_LIBROCKCOMPILER OFF CACHE BOOL "" FORCE)
  # rocmlirTriton's mlir/test/common_utils imports pip pybind11 at configure
  # time. hip-ep does not run those tests, so skip that tree.
  set(MLIR_INCLUDE_TESTS OFF CACHE BOOL "" FORCE)
  # rocMLIR's root CMakeLists rejects any Windows compiler that is not clang-cl
  # (it checks CMAKE_CXX_COMPILER_ID/SIMULATE_ID right after project()), which
  # the cl.exe this project builds with fails. ROCMLIR_ALLOW_MSVC (added
  # upstream by ROCm/rocmlirTriton#538) opts out of that check and of the
  # pre-project() clang-cl/lld-link search, which as a subdirectory would fire
  # too late to pick the compiler anyway.
  if(MSVC)
    set(ROCMLIR_ALLOW_MSVC ON CACHE BOOL "" FORCE)
  endif()
  if(NOT DEFINED rocmlirtriton_SOURCE_DIR)
    FetchContent_Declare(rocmlirtriton
      GIT_REPOSITORY ${DEP_URL_rocmlirtriton}
      GIT_TAG ${DEP_HASH_rocmlirtriton}
      # Full fetch: the pin is a non-tip commit (a shallow clone cannot check
      # it out). SOURCE_SUBDIR external keeps this populate-only; LLVM is a
      # separate clone and is not taken from this checkout.
      GIT_SHALLOW FALSE
      SOURCE_SUBDIR external
      EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(rocmlirtriton)
    _apply_rocmlirtriton_patch("${rocmlirtriton_SOURCE_DIR}")
  endif()
  # Triton's CMake runs `find_package(MLIR REQUIRED CONFIG)` (and LLVM/LLD)
  # WITHOUT NO_DEFAULT_PATH, so it searches CMAKE_PREFIX_PATH. In the embedded
  # LLVM path this project builds LLVM/MLIR via add_subdirectory and hand-sets
  # the consumer variables (HIPDNN_LLVM_EMBEDDED) instead of installing a
  # package, and it also puts THEROCK_DIST on CMAKE_PREFIX_PATH for
  # find_package(hip). Without an in-tree MLIR package ahead of it, Triton would
  # resolve ROCm's bundled MLIR/LLVM and compile the NVIDIA backend against the
  # wrong (ABI-incompatible) LLVM headers. The embedded sub-build DOES emit
  # usable build-tree package configs -- point Triton at them and PREPEND so
  # they win over the ROCm SDK on the search path.
  if(HIPDNN_LLVM_EMBEDDED)
    if(EXISTS "${CMAKE_BINARY_DIR}/lib/cmake/mlir/MLIRConfig.cmake")
      list(PREPEND CMAKE_PREFIX_PATH
        "${CMAKE_BINARY_DIR}/lib/cmake/mlir"
        "${CMAKE_BINARY_DIR}/lib/cmake/lld"
        "${llvm-project_BINARY_DIR}/lib/cmake/llvm")
    endif()
    # Triton's build_helpers derives LLVM_INCLUDE_DIRS/LLVM_LIBRARY_DIR from
    # LLVM_SYSPATH; point it at the real LLVM build prefix (its /include and
    # /lib), otherwise triton.cmake defaults it to an empty in-tree path and the
    # NVIDIA backend compiles against ROCm's LLVM headers. (No longer used for a
    # fat-library archive -- that is disabled -- but still consumed here.)
    set(LLVM_SYSPATH "${llvm-project_BINARY_DIR}"
        CACHE PATH "LLVM build prefix consumed by rocmlirTriton/Triton" FORCE)
  endif()

  set(ROCM_PATH "${THEROCK_DIST}")

  # rocmlirTriton fetches Triton and a second, AMDGPU-only LLVM for
  # triton_amd_codegen, and defaults both to branch tips. FORCE so an existing
  # cache picks up a bump.
  # Both are fetched as "<repository>/archive/<commit>.tar.gz"; the base may be
  # a local copy prefetched by hipdnn_github_archive_base.
  hipdnn_github_archive_base("${DEP_URL_triton}" "${DEP_HASH_triton}"
                             _triton_archive_base)
  hipdnn_github_archive_base("${DEP_URL_amd_codegen_llvm}"
                             "${DEP_HASH_amd_codegen_llvm}"
                             _amd_codegen_llvm_archive_base)
  set(ROCMLIR_TRITON_GIT_REPOSITORY "${_triton_archive_base}" CACHE STRING "" FORCE)
  set(ROCMLIR_TRITON_GIT_BRANCH "${DEP_HASH_triton}" CACHE STRING "" FORCE)
  set(ROCMLIR_AMD_CODEGEN_LLVM_GIT_REPOSITORY "${_amd_codegen_llvm_archive_base}"
      CACHE STRING "" FORCE)
  set(ROCMLIR_AMD_CODEGEN_LLVM_GIT_BRANCH "${DEP_HASH_amd_codegen_llvm}"
      CACHE STRING "" FORCE)
  set(ROCMLIR_AMD_CODEGEN_LLVM_REVISION "${DEP_HASH_amd_codegen_llvm}"
      CACHE STRING "" FORCE)

  # rocMLIR's mlir/CMakeLists.txt sets LLVM_ENABLE_WERROR before including
  # HandleLLVMOptions, so every diagnostic in its tree is fatal, and it layers
  # -Wshadow/-Wformat=2/-Wundef/-Wmissing-declarations on top of -Wall -Wextra.
  # GCC flags patterns Clang does not (-Wmaybe-uninitialized has no Clang
  # equivalent), so the Windows build is clean while GCC fails on rocMLIR's own
  # sources. Relax the promotion for this vendored subtree; the warnings still
  # print. Directory COMPILE_OPTIONS land after CMAKE_CXX_FLAGS -- where
  # HandleLLVMOptions puts -Werror -- so -Wno-error wins.
  #
  # Restored right after add_subdirectory: add_subdirectory(morphizen) below
  # relies on -Werror being live (hence onnx-ir-imp's own -Wno-error=conversion),
  # and leaking this would silently disarm it for the whole project.
  get_directory_property(_hipep_copts_before COMPILE_OPTIONS)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wno-error>)
  endif()

  add_subdirectory("${rocmlirtriton_SOURCE_DIR}"
                   "${CMAKE_BINARY_DIR}/rocmlirTriton" EXCLUDE_FROM_ALL)

  # TritonToHsaco dlopens triton_amd_codegen by bare name. rocmlirTriton copies
  # it into the build lib dir and does not install it (that rule is on the
  # disabled fat-library path). Windows resolves the name next to the exe;
  # Linux resolves it through LD_LIBRARY_PATH, which the RMT package sets to
  # the install lib dir.
  if(WIN32)
    set(_triton_amd_codegen_name "triton_amd_codegen.dll")
    set(_triton_amd_codegen_dest "bin")
  else()
    set(_triton_amd_codegen_name "libtriton_amd_codegen.so")
    set(_triton_amd_codegen_dest "lib")
  endif()
  set(_triton_amd_codegen_path
      "${CMAKE_BINARY_DIR}/lib/${_triton_amd_codegen_name}")
  install(CODE "
    if(NOT EXISTS \"${_triton_amd_codegen_path}\")
      message(FATAL_ERROR
        \"triton_amd_codegen was not built: ${_triton_amd_codegen_path}\")
    endif()
    file(INSTALL \"${_triton_amd_codegen_path}\"
      DESTINATION \"\${CMAKE_INSTALL_PREFIX}/${_triton_amd_codegen_dest}\")
  ")

  set_directory_properties(PROPERTIES COMPILE_OPTIONS "${_hipep_copts_before}")

  # Curated rock/triton link closure. rocMLIR maintains this list for its fat
  # archive in mlir/tools/rocmlir-lib/librockcompiler_deps.cmake (set(__rocmlir_libs
  # ...)); read it and link those as TARGETS so CMake resolves the transitive
  # closure and the linker pulls only what is referenced -- no bundled second
  # copy of LLVM/MLIR. Drop the MLIRCAPI* members: the C-API is unused now that
  # hip-rocmlir-compiler calls the rock C++ API directly. That generated file
  # only runs set(...) (no side effects), so it is safe to include here.
  set(_rocmlir_deps_file
      "${rocmlirtriton_SOURCE_DIR}/mlir/tools/rocmlir-lib/librockcompiler_deps.cmake")
  if(EXISTS "${_rocmlir_deps_file}")
    include("${_rocmlir_deps_file}")
    set(_rocmlir_link_closure "")
    foreach(_lib IN LISTS __rocmlir_libs)
      if(NOT _lib MATCHES "^MLIRCAPI" AND TARGET ${_lib})
        list(APPEND _rocmlir_link_closure "${_lib}")
      endif()
    endforeach()
    # The rock closure references Triton conversion/dialect libraries
    # (TritonGPUToLLVM, TritonNVIDIAGPUToLLVM, GluonTransforms, ...) that the
    # fat-library path bundles via the TRITON_LIBS global property rather than
    # __rocmlir_libs. Append them (and plugins) so the direct-link closure is
    # complete.
    get_property(_triton_libs GLOBAL PROPERTY TRITON_LIBS)
    get_property(_triton_plugins GLOBAL PROPERTY TRITON_PLUGINS)
    foreach(_lib IN LISTS _triton_libs _triton_plugins)
      if(TARGET ${_lib})
        list(APPEND _rocmlir_link_closure "${_lib}")
      endif()
    endforeach()
    set(HIPDNN_ROCMLIR_LINK_LIBS "${_rocmlir_link_closure}"
        CACHE INTERNAL "rocMLIR/Triton C++ link closure for in-tree consumers")
  else()
    message(FATAL_ERROR
      "rocMLIR link-closure list not found: ${_rocmlir_deps_file}")
  endif()
endif()

# ===========================================================================
# EP deps: morphizen build setup, ONNX Runtime, protobuf, then
# add_subdirectory(morphizen). protobuf/ORT are resolved before the
# subdirectory so morphizen reuses the same targets.
# ===========================================================================

function(morphizen_add_version_info)
  set(options)
  set(oneValueArgs COMPONENT DIR)
  set(multiValueArgs)
  cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}"
                        ${ARGN})
  # Query git directly instead of testing for a .git directory: a linked
  # worktree has .git as a file, and that test would reject it.
  execute_process(
    COMMAND "git" rev-parse HEAD
    WORKING_DIRECTORY "${ARG_DIR}"
    OUTPUT_VARIABLE TMP_GIT_COMMIT
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(
    COMMAND "git" describe --tags --abbrev=1 HEAD
    WORKING_DIRECTORY "${ARG_DIR}"
    OUTPUT_VARIABLE TMP_VERSION
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT TMP_GIT_COMMIT)
    set(TMP_GIT_COMMIT "N/A")
  endif()
  if(NOT TMP_VERSION)
    set(TMP_VERSION "N/A")
  endif()
  set(COMP_GIT_COMMIT ${TMP_GIT_COMMIT} PARENT_SCOPE)
  set(COMP_VERSION ${TMP_VERSION} PARENT_SCOPE)
  message(STATUS "FindPackage Version info: ${ARG_COMPONENT}=${TMP_GIT_COMMIT} ${TMP_VERSION}")
endfunction()

## MorphiZen is vendored in-tree as a git subtree under morphizen.
if(NOT EXISTS "${CMAKE_SOURCE_DIR}/morphizen/CMakeLists.txt")
  message(FATAL_ERROR "MorphiZen sources not found under morphizen (expected as an in-tree git subtree).")
endif()
message(STATUS "Using MorphiZen subtree: morphizen")

# Force static linking for glog to avoid runtime library conflicts
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)
set(GLOG_BUILD_SHARED OFF CACHE BOOL "Build glog shared library" FORCE)

# MorphiZen EP build settings, forced before add_subdirectory consumes them.
set(morphizen_ENABLE_RYZENAI_BIN_METADATA OFF CACHE BOOL "Disable ryzenai_bin_metadata" FORCE)
if(NOT morphizen_OUTPUT_NAME)
  set(morphizen_OUTPUT_NAME "hipgpu" CACHE STRING "Set output name" FORCE)
endif()
if(NOT MORPHIZEN_EP_REGISTRATION_NAME)
  set(MORPHIZEN_EP_REGISTRATION_NAME "hipgpu" CACHE STRING "EP registration name for ORT" FORCE)
endif()
set(MORPHIZEN_JSON_CONFIG_FILE "${CMAKE_CURRENT_SOURCE_DIR}/etc/morphizen_config.json")

# ONNX Runtime resolution (find_package first, official release zip fallback).
#
# The EP links onnxruntime::onnxruntime (headers + import lib). We resolve it
# here, BEFORE add_subdirectory(morphizen), so morphizen's
# find_onnxruntime.cmake -- guarded by `if(NOT TARGET onnxruntime::onnxruntime)`
# -- reuses our target instead of running its own find_package.
#
# Tier 1: find_package against CMAKE_PREFIX_PATH (CI installs a source-built
#   ORT, possibly carrying unreleased patches, into its prefix -> hits here).
# Tier 2: download the official microsoft/onnxruntime release zip (public host)
#   and synthesize the IMPORTED target. ORT is NOT built as a subdirectory:
#   its CMake vendors its own protobuf/abseil/flatbuffers/onnx at versions that
#   collide with ours, so a source subbuild is not viable (download only).
find_package(onnxruntime CONFIG QUIET)
if(NOT onnxruntime_FOUND AND NOT TARGET onnxruntime::onnxruntime)
  # deps.txt pins a single onnxruntime row (release base URL + version in the
  # hash column); derive the per-OS release archive name from the host.
  set(ORT_VERSION "${DEP_HASH_onnxruntime}")
  if(WIN32)
    set(_ort_archive "onnxruntime-win-x64-${ORT_VERSION}.zip")
  else()
    set(_ort_archive "onnxruntime-linux-x64-${ORT_VERSION}.tgz")
  endif()
  set(_ort_url "${DEP_URL_onnxruntime}/v${ORT_VERSION}/${_ort_archive}")

  message(STATUS "onnxruntime not found via find_package; fetching ${_ort_url}")
  FetchContent_Declare(onnxruntime URL "${_ort_url}")
  FetchContent_MakeAvailable(onnxruntime)

  add_library(onnxruntime::onnxruntime SHARED IMPORTED)
  if(WIN32)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${onnxruntime_SOURCE_DIR}/include"
      IMPORTED_IMPLIB "${onnxruntime_SOURCE_DIR}/lib/onnxruntime.lib"
      IMPORTED_LOCATION "${onnxruntime_SOURCE_DIR}/lib/onnxruntime.dll")
  else()
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${onnxruntime_SOURCE_DIR}/include"
      IMPORTED_LOCATION "${onnxruntime_SOURCE_DIR}/lib/libonnxruntime.so")
  endif()

  # check-ort-version.cmake reads this; the synthesized path must set it
  # explicitly or the version gate degrades to a WARNING.
  set(onnxruntime_VERSION "${ORT_VERSION}")
  message(STATUS "onnxruntime::onnxruntime synthesized from release zip (v${ORT_VERSION})")
endif()

# Version info baked into the EP. Written after ORT resolution because
# onnxruntime_VERSION is only set there.
morphizen_add_version_info(COMPONENT hip-ep DIR "${CMAKE_SOURCE_DIR}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/version.txt"
     "hip-ep;${COMP_GIT_COMMIT};${COMP_VERSION}\n"
     "onnxruntime;;${onnxruntime_VERSION}\n")
set(MORPHIZEN_VERSION_INFO_FILE "${CMAKE_CURRENT_BINARY_DIR}/version.txt")

# protobuf (+ bundled abseil). Name "Protobuf" matches morphizen's
# FetchContent_Declare so the first-populated wins and morphizen reuses it.
# CMAKE_CXX_STANDARD=17 is required (abseil pins its installed options.h ABI
# from a configure-time _MSVC_LANG probe; C++14 default -> CopyToEncodedBuffer
# link error). See windows-build.yml "Build protobuf from source".
find_package(Protobuf CONFIG QUIET)
if(NOT Protobuf_FOUND AND NOT TARGET protobuf::libprotobuf)
  message(STATUS "protobuf not found; building from source (${DEP_HASH_protobuf})")
  set(protobuf_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(protobuf_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(protobuf_WITH_ZLIB OFF CACHE BOOL "" FORCE)
  set(protobuf_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(protobuf_INSTALL ON CACHE BOOL "" FORCE)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON CACHE BOOL "" FORCE)
  # SYSTEM marks protobuf's (and bundled abseil's) include dirs as system
  # headers so their C4100/C4127/etc. warnings don't trip morphizen-core's
  # /W4 /WX. Mirrors morphizen's own protobuf FetchContent_Declare.
  FetchContent_Declare(Protobuf
    SYSTEM
    GIT_REPOSITORY ${DEP_URL_protobuf}
    GIT_TAG ${DEP_HASH_protobuf}
    GIT_SHALLOW TRUE
    GIT_SUBMODULES_RECURSE TRUE
    EXCLUDE_FROM_ALL)
  FetchContent_MakeAvailable(Protobuf)
  # morphizen/unit-test/.../proto.cmake calls find_package(Protobuf CONFIG
  # REQUIRED). FetchContent exposes protobuf:: targets but does not always
  # populate Protobuf_DIR for a nested CONFIG-mode find.
  if(TARGET protobuf::libprotobuf)
    if(EXISTS "${Protobuf_BINARY_DIR}/protobuf-config.cmake")
      set(Protobuf_DIR "${Protobuf_BINARY_DIR}" CACHE PATH
          "Protobuf package config (FetchContent)" FORCE)
    elseif(EXISTS "${Protobuf_BINARY_DIR}/cmake/protobuf-config.cmake")
      set(Protobuf_DIR "${Protobuf_BINARY_DIR}/cmake" CACHE PATH
          "Protobuf package config (FetchContent)" FORCE)
    endif()
  endif()
endif()

# Add morphizen subdirectory.
#
# GCC -Wconversion on protobuf >=22 *.pb.h accessors is suppressed at the
# root by marking the generated-header BINARY_DIR as SYSTEM in
# morphizen-{core-static,pattern}; the SYSTEM propagation handles all
# transitive consumers, so no parent-side -Werror override is needed.
# onnx-ir-imp still needs a per-target `-Wno-error=conversion` because
# its .pb.h surface comes from external `onnx_proto` whose
# INTERFACE_INCLUDE_DIRECTORIES we don't control (upstream onnx fix is a
# follow-up).
#
# Cross-wire BUILD_MOCK_RUNTIME (this project) <-> morphizen's HIP GPU
# allocator option so the same build invocation does the right thing on
# both sides:
#
#   * Real build (BUILD_MOCK_RUNTIME=OFF): we want morphizen's HIP allocator,
#     which means find_package(hip) needs HIP_PLATFORM seeded *before*
#     add_subdirectory(morphizen) below; otherwise TheRock's
#     hip-config.cmake errors out with "Unexpected HIP_PLATFORM:".
#     (lib/Runtime/Kernels/cmake/hip_utils.cmake seeds it too, but
#     that subdir is added later in the top-level CMakeLists.txt.)
#     Morphizen's option default is already ON, so we don't have to FORCE
#     it -- but we don't actively turn it off either.
#
#   * Mock build (BUILD_MOCK_RUNTIME=ON, the project default): the toolchain
#     by definition has no ROCm SDK, so find_package(hip REQUIRED) inside
#     morphizen's ort-bridge would fail at configure time. Force morphizen's
#     allocator OFF so the EP DLL still compiles in mock mode (it just won't
#     register a HIP-backed allocator -- which is fine, mock can't run on
#     GPU anyway). Morphizen's own configure-time WARNING for ORT_BRIDGE +
#     ALLOCATOR=OFF is the expected, advertised-behavior signal here.
if(BUILD_MOCK_RUNTIME)
  set(morphizen_ENABLE_HIP_GPU_ALLOCATOR OFF CACHE BOOL "disabled in mock builds (no ROCm SDK available)" FORCE)
else()
  if(NOT DEFINED HIP_PLATFORM)
    set(HIP_PLATFORM "amd" CACHE STRING "HIP platform (amd or nvidia)")
  endif()
  # Claim the hip:: targets in top-level scope first: hip-targets.cmake creates
  # them non-GLOBAL, so a subdirectory find_package(hip) would hide them from
  # the compiler-rt fix-up at the end of the top-level CMakeLists. Later calls
  # reuse these via hip-targets.cmake's already-defined early return.
  find_package(hip CONFIG QUIET)
endif()

hipdnn_msvc_ninja_host_launcher()
add_subdirectory(morphizen)

# flatbuffers (the schemas/ + lib/* targets consume flatbuffers::flatbuffers +
# flatc; no EP-side target names the package itself -- the EP picks up the
# generated readers transitively through the compiler libraries it links).
# Version-pinned: the schemas use string field defaults under --gen-object-api,
# which require flatc >= the pinned version. An older flatbuffers that happens
# to sit on CMAKE_PREFIX_PATH (e.g. TheRock bundles an older one) is rejected
# here so the from-source build provides a new-enough flatc.
string(REGEX REPLACE "^v" "" _fb_version "${DEP_HASH_flatbuffers}")
find_package(flatbuffers ${_fb_version} CONFIG QUIET)
if(NOT flatbuffers_FOUND AND NOT TARGET flatbuffers::flatbuffers)
  message(STATUS "flatbuffers >= ${_fb_version} not found; building from source")
  set(FLATBUFFERS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(FLATBUFFERS_BUILD_FLATC ON CACHE BOOL "" FORCE)
  set(FLATBUFFERS_BUILD_FLATLIB ON CACHE BOOL "" FORCE)
  FetchContent_Declare(flatbuffers
    GIT_REPOSITORY ${DEP_URL_flatbuffers}
    GIT_TAG ${DEP_HASH_flatbuffers}
    GIT_SHALLOW TRUE
    EXCLUDE_FROM_ALL)
  FetchContent_MakeAvailable(flatbuffers)
  # The source build defines the plain `flatbuffers`/`flatc` targets but NOT the
  # `flatbuffers::` namespaced aliases that the installed package config exports.
  # Create them so downstream guards (`if(NOT TARGET flatbuffers::flatbuffers)`)
  # and consumers see the from-source build instead of falling back to an older
  # flatbuffers on CMAKE_PREFIX_PATH (e.g. TheRock's).
  if(NOT TARGET flatbuffers::flatbuffers AND TARGET flatbuffers)
    add_library(flatbuffers::flatbuffers ALIAS flatbuffers)
  endif()
  if(NOT TARGET flatbuffers::flatc AND TARGET flatc)
    add_executable(flatbuffers::flatc ALIAS flatc)
  endif()
endif()
