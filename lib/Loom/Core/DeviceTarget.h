/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- DeviceTarget.h - The GPU Loom compiles packed matmuls for ----------===//
//
// Model compilation targets the calling thread's current HIP device. Packed
// images record its processor and physical compute-unit count, and the
// runtime refuses a device that differs (include/hip/Runtime/
// PackedDeviceProfile.h). HIP and ROCr are loaded at call time, not linked:
// hip-compiler links the compiler but only compiles, and a load-time HIP
// import would stop it starting where no driver is installed.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_COMPILER_LOOM_DEVICETARGET_H
#define HIP_COMPILER_LOOM_DEVICETARGET_H

#include "llvm/Support/Error.h"

#include <cstdint>
#include <string>

namespace mlir::hip::loom {

struct DeviceTarget {
  /// gcnArchName without target features, e.g. "gfx1151".
  std::string processor;
  /// Physical compute units as ROCr reports them (HIP may count WGPs).
  int64_t computeUnits = 0;
};

/// The current HIP device, or an error when no HIP runtime, ROCr or device
/// answers. Each device is queried once per process.
llvm::Expected<DeviceTarget> queryCurrentDevice();

} // namespace mlir::hip::loom

#endif // HIP_COMPILER_LOOM_DEVICETARGET_H
