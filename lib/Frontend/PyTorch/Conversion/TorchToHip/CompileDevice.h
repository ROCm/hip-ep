/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_FRONTEND_PYTORCH_COMPILE_DEVICE_H
#define HIP_FRONTEND_PYTORCH_COMPILE_DEVICE_H

#include "mlir/IR/Value.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "llvm/ADT/StringRef.h"

#include <cctype>
#include <cstdint>
#include <optional>

namespace mlir::hip::pytorch {

/// Parses a decimal device ordinal without sign or leading garbage.
inline std::optional<int64_t> parseDeviceOrdinal(llvm::StringRef text) {
  int64_t ordinal;
  if (text.empty() || text.getAsInteger(10, ordinal) || ordinal < 0 ||
      !std::isdigit(static_cast<unsigned char>(text.front())))
    return std::nullopt;
  return ordinal;
}

/// Returns true when `device` selects the device the graph is compiled for.
///
/// The importer spells devices as str(torch.device): "cuda" (also used by
/// ROCm builds of PyTorch) means the current device, which is the compile
/// device, and "cuda:<N>" names an explicit ordinal. None is accepted only
/// when `noneInheritsInput` is set, i.e. for *_like ops that take the device
/// of their input.
///
/// `ordinal` is a parameter on purpose: the backend C ABI currently compiles
/// for device 0 only (Backend.cpp rejects `device != 0`), so callers use the
/// default, but multi-device support can later pass the real compile ordinal
/// without touching every lowering.
inline bool isCompileDevice(Value device, bool noneInheritsInput,
                            int64_t ordinal = 0) {
  if (isa<torch::Torch::NoneType>(device.getType()))
    return noneInheritsInput;
  auto constant = device.getDefiningOp<torch::Torch::ConstantDeviceOp>();
  if (!constant)
    return false;
  llvm::StringRef name = constant.getValue();
  if (name == "cuda")
    return true;
  if (!name.consume_front("cuda:"))
    return false;
  std::optional<int64_t> parsed = parseDeviceOrdinal(name);
  return parsed && *parsed == ordinal;
}

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_COMPILE_DEVICE_H
