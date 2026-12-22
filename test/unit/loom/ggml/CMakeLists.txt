##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Validation-only libraries built against a llama.cpp checkout and its GGML
# shared libraries, outside the hip-ep build; hip-ep never links or ships them.
#
#   loom_ggml_reference  GGML's CPU quantizers and dequantizers for the
#                        encodings gguf-py cannot handle (ggml_reference.py).
#                        Pass it to hip-ep as HIP_EP_LOOM_TEST_GGML_REFERENCE.
#
# Build it with the llama.cpp that ggml_reference.py names:
#
#   cmake -S test/unit/loom/ggml -B build-ggml \
#     -DLLAMA_SOURCE_DIR=<llama.cpp checkout> \
#     -DLLAMA_LIBRARY_DIR=<llama.cpp build>/bin
#   cmake --build build-ggml

cmake_minimum_required(VERSION 3.24)
project(LoomGgmlReference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(LLAMA_SOURCE_DIR "" CACHE PATH "llama.cpp checkout whose GGML the libraries use")
set(LLAMA_LIBRARY_DIR "" CACHE PATH "Directory holding that checkout's GGML shared libraries")
if(NOT EXISTS "${LLAMA_SOURCE_DIR}/ggml/src/ggml-quants.h")
  message(FATAL_ERROR "Set LLAMA_SOURCE_DIR to a llama.cpp checkout")
endif()

find_library(GGML_BASE_LIBRARY NAMES ggml-base PATHS "${LLAMA_LIBRARY_DIR}"
             NO_DEFAULT_PATH REQUIRED)

add_library(loom_ggml_reference SHARED reference.cpp)
target_include_directories(loom_ggml_reference PRIVATE
  "${LLAMA_SOURCE_DIR}/ggml/include" "${LLAMA_SOURCE_DIR}/ggml/src")
target_link_libraries(loom_ggml_reference PRIVATE "${GGML_BASE_LIBRARY}")
# The reference arithmetic must run exactly as written.
target_compile_options(loom_ggml_reference PRIVATE -fno-fast-math -ffp-contract=off)
