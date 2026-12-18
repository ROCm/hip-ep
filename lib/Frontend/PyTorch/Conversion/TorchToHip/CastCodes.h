/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_FRONTEND_PYTORCH_CAST_CODES_H
#define HIP_FRONTEND_PYTORCH_CAST_CODES_H

#include "mlir/IR/Types.h"

#include <cstdint>
#include <optional>

namespace mlir::hip::pytorch {

// hip.cast selects its target through ONNX TensorProto element codes.
inline constexpr int64_t kCastFloat32 = 1;
inline constexpr int64_t kCastInt32 = 6;
inline constexpr int64_t kCastInt64 = 7;
inline constexpr int64_t kCastBool = 9;
inline constexpr int64_t kCastFloat16 = 10;
inline constexpr int64_t kCastFloat64 = 11;
inline constexpr int64_t kCastBFloat16 = 16;

/// Return the hip.cast code of the element types this frontend lowers, or
/// nullopt so callers can fail the rewrite before creating any op.
inline std::optional<int64_t> getCastCode(Type type) {
  if (type.isF32())
    return kCastFloat32;
  if (type.isF16())
    return kCastFloat16;
  if (type.isBF16())
    return kCastBFloat16;
  if (type.isF64())
    return kCastFloat64;
  if (type.isSignlessInteger(1))
    return kCastBool;
  if (type.isSignlessInteger(32))
    return kCastInt32;
  if (type.isSignlessInteger(64))
    return kCastInt64;
  return std::nullopt;
}

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_CAST_CODES_H
