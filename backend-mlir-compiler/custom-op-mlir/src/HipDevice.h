/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DEVICE_H
#define HIP_DEVICE_H

#include <cstddef>
#include <cstdint>
#include <string>

namespace mlir_compilation::customop {

// HIP device ordinal the EP compiles for and runs on, chosen by pickHipDevice.
// The first call that lists devices (by LUID or HIP ordinal) fixes it for the
// process; later lists that do not include it are ignored with a warning.
// Until then, a call without a list returns the device picked from all
// devices without fixing it.
int selectHipDevice(const uint64_t *luids = nullptr, size_t luid_count = 0,
                    const int *ordinals = nullptr, size_t ordinal_count = 0);

// Fixes the explicitly requested `ordinal` for the process, regardless of its
// architecture. Returns a HipDeviceRequest value: Ok, Invalid when HIP has no
// such device, or Conflict when the process already uses another device, fixed
// or used before any device was fixed. `locked` receives the device in use, or
// -1.
int requireHipDevice(int ordinal, int *locked);

// Makes selectHipDevice() the calling thread's current HIP device.
void useSelectedHipDevice();

// Host HIP calls for bitcode allocations. Keep HIP headers out of LLVM JIT
// code.
int allocateDeviceMemory(void **pointer, size_t bytes);
int freeDeviceMemory(void *pointer);

// gcnArchName of selectHipDevice() without its ":<feature>" suffix; gfx1151
// when it cannot be read.
std::string selectedHipDeviceArch();

} // namespace mlir_compilation::customop

#endif // HIP_DEVICE_H
