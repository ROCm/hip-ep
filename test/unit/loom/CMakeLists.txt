##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Loom backend tests. test/unit/CMakeLists.txt adds this directory only with
# HIP_EP_ENABLE_LOOM, so a build without the backend registers none of them.
# The Python schedule and registry checks need neither the toolchain package
# nor a GPU; the GPU tests exit 77 (skipped) without a GPU the package targets.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
# Packed matmul's schedule folder: tables, rules, sources, sweep and generator.
set(_matmul_schedules "${PROJECT_SOURCE_DIR}/lib/Loom/Ops/MatmulPacked/Schedules")
set(_matmul_schedule_generator "${_matmul_schedules}/generator")

# The format registry matches hip.matmul_packed's encodings and the recipes'
# decoder capabilities.
add_test(NAME Loom.FormatRegistry
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/format_registry.py"
          "${PROJECT_SOURCE_DIR}")

# The codebook bytes match the per-table hashes recorded with their GGML
# source (lib/Loom/Formats/extract_codebooks.py rebuilds them from it).
add_test(NAME Loom.Codebooks
  COMMAND "${Python3_EXECUTABLE}"
          "${PROJECT_SOURCE_DIR}/lib/Loom/Formats/extract_codebooks.py" --verify)

# Kernels, schedules and tables never name a format; they query the decoder
# capabilities in Formats/Recipes/quantization/ggml/capabilities.loom. Every
# schedule folder an operator registers (HIP_LOOM_SCHEDULE_FOLDERS) must hold
# tables.
get_property(_loom_schedule_folders GLOBAL PROPERTY HIP_LOOM_SCHEDULE_FOLDERS)
set(_loom_schedule_folder_args "")
foreach(_folder IN LISTS _loom_schedule_folders)
  list(APPEND _loom_schedule_folder_args --schedules "${_folder}")
endforeach()
add_test(NAME Loom.FormatBlindRecipes
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/format_blind_recipes.py"
          "${PROJECT_SOURCE_DIR}" ${_loom_schedule_folder_args})

add_test(NAME Loom.ScheduleInputs
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/schedule_inputs.py"
          "${_matmul_schedule_generator}/schedule_library.py")

# The shipped tables are what Ops/MatmulPacked/Schedules/regenerate.py builds from its sources.
add_test(NAME Loom.ScheduleTablesUpToDate
  COMMAND "${Python3_EXECUTABLE}" -B
          "${_matmul_schedules}/regenerate.py" --check)

add_test(NAME Loom.ScheduleInterpolate
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/schedule_interpolate_test.py"
          "${_matmul_schedule_generator}")

# The shipped interpolation rule is the one leave-one-shape-out on the gfx1151
# measurements of the five training encodings selects.
add_test(NAME Loom.ScheduleInterpolationChoice
  COMMAND "${Python3_EXECUTABLE}" -B "${_matmul_schedule_generator}/schedule_interpolate.py"
          "${_matmul_schedules}/sources/gfx1151-q4_K-f32-2026-12.jsonl.gz"
          "${_matmul_schedules}/sources/gfx1151-iq2_xxs-f32-2026-12.jsonl.gz"
          "${_matmul_schedules}/sources/gfx1151-q1_0-f32-2026-12.jsonl.gz"
          "${_matmul_schedules}/sources/gfx1151-iq1_s-f32-2026-12.jsonl.gz"
          "${_matmul_schedules}/sources/gfx1151-q6_K-f32-2026-12.jsonl.gz"
          --encoding q4_K iq2_xxs q1_0 iq1_s q6_K
          --previous "${_matmul_schedules}/sources/gfx1151-f32-previous.lut.json"
          --keep "${_matmul_schedules}/sources/gfx1151-f32-keep.jsonl"
          --epsilon 0.0373 0.0362 --band-edges 16
          --agreement "${_matmul_schedules}/gfx1201.lut.json"
          --midpoint-margin 0.15 --forward-margin 0.4 --forward-every
          --previous-below 9
          --check-table "${_matmul_schedules}/gfx1151.lut.json"
          --expect nearest midpoint)

# The gfx1201 FP32 table's rule is the one the same selection picks on its own
# timings (regenerate.py).
add_test(NAME Loom.ScheduleInterpolationChoiceGfx1201
  COMMAND "${Python3_EXECUTABLE}" -B "${_matmul_schedule_generator}/schedule_interpolate.py"
          "${_matmul_schedules}/sources/gfx1201-q4_K-f32-2026-12.jsonl.gz"
          "${_matmul_schedules}/sources/gfx1201-iq2_xxs-f32-2026-12.jsonl.gz"
          "${_matmul_schedules}/sources/gfx1201-q1_0-f32-2026-12.jsonl.gz"
          "${_matmul_schedules}/sources/gfx1201-iq1_s-f32-2026-12.jsonl.gz"
          "${_matmul_schedules}/sources/gfx1201-q6_K-f32-2026-12.jsonl.gz"
          --encoding q4_K iq2_xxs q1_0 iq1_s q6_K
          --previous "${_matmul_schedules}/sources/gfx1201-f32-previous.lut.json"
          --keep "${_matmul_schedules}/sources/gfx1201-f32-keep.jsonl"
          --epsilon 0.0440 0.0377 --band-edges 16 --midpoint-margin 0.15 --forward-margin 0.4
          --measured-reach 0.15
          --check-table "${_matmul_schedules}/gfx1201.lut.json"
          --expect nearest midpoint)

add_test(NAME Loom.ScheduleGenerator
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/schedule_generate_test.py"
          "${_matmul_schedule_generator}/schedule_generate.py")

# The tuning sweep's CPU stages (Ops/MatmulPacked/Schedules/sweep): the plan of a
# small spec, the sampled indices, and the resample, repeats, noise and sources
# stages on synthetic records. No build or GPU.
add_test(NAME Loom.TuningSweep
  COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tuning_sweep_test.py"
          "${_matmul_schedules}/sweep")

# The decoder block layouts in the C++ registry.
add_executable(test-loom-decoder-layouts test_loom_decoder_layouts.cpp)
target_compile_features(test-loom-decoder-layouts PRIVATE cxx_std_17)
target_include_directories(test-loom-decoder-layouts PRIVATE
  "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_SOURCE_DIR}/lib/Loom/Core"
  "${PROJECT_SOURCE_DIR}/lib/Loom/Formats"
  "${PROJECT_SOURCE_DIR}/lib/Loom/Ops/MatmulPacked/Compiler"
  ${LLVM_INCLUDE_DIRS})
target_link_libraries(test-loom-decoder-layouts PRIVATE LLVMSupport)
add_test(NAME Loom.DecoderLayouts COMMAND test-loom-decoder-layouts)

# The tests below need the Loom toolchain package.
# hip-loom-prepare on one small packed matmul from the packaged recipes.
add_test(NAME Loom.PrepareTool
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/loom_prepare_tool.py"
          --package "${PROJECT_BINARY_DIR}/share/hip-ep/loom")

# Host launch lowering of the boolean operations hip-loom-prepare exports.
add_executable(test-loom-host-launch test_loom_host_launch.cpp)
target_include_directories(test-loom-host-launch PRIVATE
  "${PROJECT_SOURCE_DIR}/lib/Loom/Core"
  "${PROJECT_SOURCE_DIR}/lib/Loom/Formats"
  "${PROJECT_SOURCE_DIR}/lib/Loom/Ops/MatmulPacked/Compiler")
target_link_libraries(test-loom-host-launch PRIVATE HipLoom MLIRLLVMDialect
  MLIRExecutionEngine MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation)
add_test(NAME Loom.HostLaunchLowering COMMAND test-loom-host-launch)

# Against a relocated copy of the installed package.
add_executable(test-loom-packed-compiler test_loom_packed_compiler.cpp)
target_include_directories(test-loom-packed-compiler PRIVATE
  "${PROJECT_SOURCE_DIR}/lib/Loom/Core"
  "${PROJECT_SOURCE_DIR}/lib/Loom/Formats"
  "${PROJECT_SOURCE_DIR}/lib/Loom/Ops/MatmulPacked/Compiler"
  "${PROJECT_SOURCE_DIR}/lib/Loom/Runtime")
target_link_libraries(test-loom-packed-compiler PRIVATE HipLoom HipSchemasLib
  MLIRLLVMDialect flatbuffers::flatbuffers)
if(HIP_LOOM_UTF8_MANIFEST)
  # The driver takes the output directory through narrow argv.
  target_sources(test-loom-packed-compiler PRIVATE "${HIP_LOOM_UTF8_MANIFEST}")
endif()
add_test(NAME Loom.CompilerPackage
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/loom_compiler_package.py"
          --driver $<TARGET_FILE:test-loom-packed-compiler>
          --package "${PROJECT_BINARY_DIR}/share/hip-ep/loom")

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(test-loom-compiler-tool test_loom_compiler_tool.cpp)
  target_include_directories(test-loom-compiler-tool PRIVATE
    "${PROJECT_SOURCE_DIR}/lib/Loom/Core")
  target_link_libraries(test-loom-compiler-tool PRIVATE HipLoom)
  add_test(NAME Loom.CompilerToolTimeout COMMAND test-loom-compiler-tool)
endif()

add_executable(test-loom-compile-scheduler test_loom_compile_scheduler.cpp)
target_include_directories(test-loom-compile-scheduler PRIVATE
  "${PROJECT_SOURCE_DIR}/lib/Loom/Core")
target_link_libraries(test-loom-compile-scheduler PRIVATE HipLoom)
add_test(NAME Loom.CompileScheduler COMMAND test-loom-compile-scheduler)

get_property(_loom_jobs_processors GLOBAL PROPERTY HIP_LOOM_PROCESSORS)
list(GET _loom_jobs_processors 0 _loom_jobs_processor)
add_test(NAME Loom.CompileJobs
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/loom_compile_jobs.py"
          $<TARGET_FILE:hip-mlir-opt> "${_loom_jobs_processor}")

add_executable(test-loom-compile-cache test_loom_compile_cache.cpp)
target_include_directories(test-loom-compile-cache PRIVATE
  "${PROJECT_SOURCE_DIR}/lib/Loom/Core")
target_link_libraries(test-loom-compile-cache PRIVATE HipLoom)
add_test(NAME Loom.CompileCache COMMAND test-loom-compile-cache)
set_tests_properties(Loom.CompileCache PROPERTIES ENVIRONMENT
  "HIP_EP_LOOM_COMPILE_CACHE=1")
add_test(NAME Loom.CompileCacheDisabled COMMAND test-loom-compile-cache --disabled)
set_tests_properties(Loom.CompileCacheDisabled PROPERTIES ENVIRONMENT
  "HIP_EP_LOOM_COMPILE_CACHE=0")
add_test(NAME Loom.CompileCacheIntegration
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/loom_compile_cache.py"
          $<TARGET_FILE:hip-mlir-opt> "${_loom_jobs_processor}")

# Unlisted shapes use the nearest listed shape's schedules (frozen rule).
add_executable(test-loom-schedule-forwarding test_loom_schedule_forwarding.cpp)
target_include_directories(test-loom-schedule-forwarding PRIVATE
  "${PROJECT_SOURCE_DIR}/lib/Loom/Core"
  "${PROJECT_SOURCE_DIR}/lib/Loom/Formats"
  "${PROJECT_SOURCE_DIR}/lib/Loom/Ops/MatmulPacked/Compiler")
target_link_libraries(test-loom-schedule-forwarding PRIVATE HipLoom)
add_test(NAME Loom.ScheduleForwarding
  COMMAND "${Python3_EXECUTABLE}" -B
          "${CMAKE_CURRENT_SOURCE_DIR}/loom_schedule_forwarding.py"
          --tool $<TARGET_FILE:test-loom-schedule-forwarding>
          --generator "${_matmul_schedule_generator}"
          --schedule-dir "${HIP_EP_LOOM_SCHEDULE_DIR}"
          --driver $<TARGET_FILE:test-loom-packed-compiler>
          --package "${PROJECT_BINARY_DIR}/share/hip-ep/loom")

# Loom-compiled images on the GPU through the core launcher, compared with
# a float64 reference. Real runtime; needs a supported GPU.
if(NOT BUILD_MOCK_RUNTIME AND THEROCK_DIST)
  find_package(hip CONFIG REQUIRED)
  # The launcher reads the GPU through ROCr on Linux and through HIP on Windows.
  set(_loom_device_rocr "")
  if(NOT WIN32)
    find_package(hsa-runtime64 CONFIG REQUIRED)
    set(_loom_device_rocr hsa-runtime64::hsa-runtime64)
  endif()
  find_program(HIP_LOOM_TEST_MLIR_TRANSLATE mlir-translate
               HINTS "${LLVM_TOOLS_BINARY_DIR}" REQUIRED)
  # The project's flatbuffers first: ROCm's include directory (via
  # hip::host) carries an older copy.
  get_target_property(_loom_fb_includes flatbuffers::flatbuffers
                      INTERFACE_INCLUDE_DIRECTORIES)
  set(_loom_device_includes
    "${PROJECT_SOURCE_DIR}/lib/Loom/Runtime"
    "${PROJECT_SOURCE_DIR}/lib/Runtime/real"
    "${PROJECT_SOURCE_DIR}/lib/Runtime"
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_BINARY_DIR}/schemas")
  if(WIN32)
    # The host and the launcher use clang extensions MSVC lacks (_Float16,
    # __atomic builtins), so HIP's clang compiles them (hip_add_executable),
    # linked with clang_rt.builtins (HIP_LOOM_TEST_CLANG_RT, test/unit) for
    # the half conversions. Include directories go to clang as plain paths.
    set(_loom_fb_paths "")
    foreach(_dir IN LISTS _loom_fb_includes)
      if(_dir MATCHES "^\\$<BUILD_INTERFACE:(.*)>$")
        list(APPEND _loom_fb_paths "${CMAKE_MATCH_1}")
      elseif(NOT _dir MATCHES "^\\$<")
        list(APPEND _loom_fb_paths "${_dir}")
      endif()
    endforeach()
    hip_add_executable(test-loom-packed-device test_loom_packed_device.cpp
      "${PROJECT_SOURCE_DIR}/lib/Loom/Runtime/packed_matmul.cpp"
      INCLUDE_DIRECTORIES ${_loom_fb_paths} ${_loom_device_includes}
      COMPILE_OPTIONS -std=c++17 -DHIPDNN_EP_REAL_RUNTIME=1
      LINK_LIBRARIES flatbuffers::flatbuffers "${HIP_LOOM_TEST_CLANG_RT}"
      DEPENDS HipSchemas hip-loom-test-runtime)
    # The compile commands read the generated image schema header.
    add_dependencies(test-loom-packed-device_hip_compile HipSchemas)
    target_sources(test-loom-packed-device PRIVATE "${HIP_LOOM_UTF8_MANIFEST}")
  else()
    add_executable(test-loom-packed-device test_loom_packed_device.cpp
      "${PROJECT_SOURCE_DIR}/lib/Loom/Runtime/packed_matmul.cpp")
    target_compile_features(test-loom-packed-device PRIVATE cxx_std_17)
    target_compile_definitions(test-loom-packed-device PRIVATE
      HIPDNN_EP_REAL_RUNTIME=1)
    target_include_directories(test-loom-packed-device BEFORE PRIVATE
      ${_loom_fb_includes})
    target_include_directories(test-loom-packed-device PRIVATE
      ${_loom_device_includes})
    target_link_libraries(test-loom-packed-device PRIVATE
      hip::host ${_loom_device_rocr} flatbuffers::flatbuffers
      ${CMAKE_DL_LIBS})
    add_dependencies(test-loom-packed-device HipSchemas)
  endif()
  add_test(NAME Loom.DeviceNumerics
    COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/loom_device_numerics.py"
            --driver $<TARGET_FILE:test-loom-packed-compiler>
            --runner $<TARGET_FILE:test-loom-packed-device>
            --package "${PROJECT_BINARY_DIR}/share/hip-ep/loom"
            --translate "${HIP_LOOM_TEST_MLIR_TRANSLATE}"
            --clang "${CLANG_EXECUTABLE}")
  set_tests_properties(Loom.DeviceNumerics PROPERTIES LABELS "gpu"
    SKIP_RETURN_CODE 77)
  # Every admissible row count launches within HIP's grid limits; the
  # launcher's selection rule on the CPU, no GPU needed.
  add_test(NAME Loom.LaunchGridLimits
    COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/loom_launch_grid_limits.py"
            --driver $<TARGET_FILE:test-loom-packed-compiler>
            --runner $<TARGET_FILE:test-loom-packed-device>
            --package "${PROJECT_BINARY_DIR}/share/hip-ep/loom"
            --translate "${HIP_LOOM_TEST_MLIR_TRANSLATE}"
            --clang "${CLANG_EXECUTABLE}")

  # Every qualified encoding against llama.cpp's gguf-py or GGML (needs
  # numpy and gguf; skipped without them).
  set(HIP_EP_LOOM_TEST_GGUF_PY "" CACHE PATH
      "gguf-py directory for Loom.DeviceNumericsAllEncodings (default: installed gguf)")
  set(_loom_gguf_py "")
  if(HIP_EP_LOOM_TEST_GGUF_PY)
    set(_loom_gguf_py --gguf-py "${HIP_EP_LOOM_TEST_GGUF_PY}")
  endif()
  # Q8_1, Q8_K, Q1_0, Q2_0, TQ1_0, TQ2_0 and NVFP4 against GGML's own CPU
  # quantizers (ggml_reference.py); validation only.
  set(HIP_EP_LOOM_TEST_GGML_REFERENCE "" CACHE FILEPATH
      "GGML reference library for Loom.DeviceNumericsAllEncodings")
  if(HIP_EP_LOOM_TEST_GGML_REFERENCE)
    list(APPEND _loom_gguf_py
         --ggml-reference "${HIP_EP_LOOM_TEST_GGML_REFERENCE}")
  endif()
  add_test(NAME Loom.DeviceNumericsAllEncodings
    COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/loom_device_numerics.py"
            --driver $<TARGET_FILE:test-loom-packed-compiler>
            --runner $<TARGET_FILE:test-loom-packed-device>
            --package "${PROJECT_BINARY_DIR}/share/hip-ep/loom"
            --translate "${HIP_LOOM_TEST_MLIR_TRANSLATE}"
            --clang "${CLANG_EXECUTABLE}"
            --gguf-reference ${_loom_gguf_py})
  set_tests_properties(Loom.DeviceNumericsAllEncodings PROPERTIES
    LABELS "gpu" SKIP_RETURN_CODE 77)
  # Projection-sized shapes across the schedule switches, so every kernel
  # family the schedules reach runs at production sizes (series item 12).
  add_test(NAME Loom.DeviceNumericsProduction
    COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/loom_device_numerics.py"
            --driver $<TARGET_FILE:test-loom-packed-compiler>
            --runner $<TARGET_FILE:test-loom-packed-device>
            --package "${PROJECT_BINARY_DIR}/share/hip-ep/loom"
            --translate "${HIP_LOOM_TEST_MLIR_TRANSLATE}"
            --clang "${CLANG_EXECUTABLE}"
            --gguf-reference --production ${_loom_gguf_py})
  set_tests_properties(Loom.DeviceNumericsProduction PROPERTIES
    LABELS "gpu" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # Every encoding against GGML decodes committed as data
  # (data/golden-decode, make_golden_decode.py); needs only numpy.
  add_test(NAME Loom.DeviceNumericsGolden
    COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/loom_device_numerics.py"
            --driver $<TARGET_FILE:test-loom-packed-compiler>
            --runner $<TARGET_FILE:test-loom-packed-device>
            --package "${PROJECT_BINARY_DIR}/share/hip-ep/loom"
            --translate "${HIP_LOOM_TEST_MLIR_TRANSLATE}"
            --clang "${CLANG_EXECUTABLE}"
            --golden)
  set_tests_properties(Loom.DeviceNumericsGolden PROPERTIES
    LABELS "gpu" SKIP_RETURN_CODE 77)
endif()
