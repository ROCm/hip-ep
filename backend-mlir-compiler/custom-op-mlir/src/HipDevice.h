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

// HIP device ordinal the EP compiles for and runs on. The first call fixes it
// for the process from `luids`, the LUIDs of the devices selected for the EP:
// with one, the device that has it; otherwise the device with a loadable
// custom kernel library and the most memory, among the listed devices when any
// is present, else device 0. Later calls return that device.
int selectHipDevice(const uint64_t *luids = nullptr, size_t count = 0);

// Makes selectHipDevice() the calling thread's current HIP device.
void useSelectedHipDevice();

// gcnArchName of selectHipDevice() without its ":<feature>" suffix; gfx1151
// when it cannot be read.
std::string selectedHipDeviceArch();

} // namespace mlir_compilation::customop

#endif // HIP_DEVICE_H
