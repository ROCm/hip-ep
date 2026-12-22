##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Runs at build time on the host: lib/Runtime/CMakeLists.txt feeds it runtime.bc
# and schemas/model_metadata.fbs to generate runtime_abi_fingerprint.cpp.
add_executable(hip-abi-fingerprint Main.cpp)
target_compile_features(hip-abi-fingerprint PRIVATE cxx_std_17)
target_link_libraries(hip-abi-fingerprint PRIVATE HipAbiFingerprintCore)
set_target_properties(hip-abi-fingerprint PROPERTIES FOLDER "mlir/Tools")
