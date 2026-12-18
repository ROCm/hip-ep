/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// What lowering a GGML MUL_MAT by a packed weight to hip.matmul_packed
// needs. The ggml backend admits a node with it (lib/HipepBackend/Ops.cpp)
// and the conversion lowers with it (PackedMatmulConversion.cpp), so a node
// the backend admits for a compiler backend's encoding is never refused by
// the lowering, which would fail the whole split.

#ifndef HIP_CONVERSION_GGMLTOHIP_PACKEDMATMULADMISSION_H
#define HIP_CONVERSION_GGMLTOHIP_PACKEDMATMULADMISSION_H

#include "hip/Dialect/Hip/IR/BlockEncodings.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MathExtras.h"

#include <array>
#include <cstdint>
#include <optional>

namespace mlir::hip {

/// Launch bounds of a packed product. Every launch a compiler backend
/// selects must fit HIP's grid limits (work-items per dimension and 2^32 - 1
/// in total) inside them; Loom.LaunchGridLimits checks Loom's kernels at
/// their corners. The largest GGUF projections have about 2^18 columns, and
/// a llama.cpp micro-batch stays far below 2^20 rows.
inline constexpr int64_t kMaxPackedMatmulRows = int64_t{1} << 20;
inline constexpr int64_t kMaxPackedMatmulColumns = int64_t{1} << 22;
inline constexpr int64_t kMaxPackedMatmulOutputs = int64_t{1} << 35;

/// Why a row count |m| (positive) of a product with |n| columns is outside
/// the launch bounds; nothing when it is within them.
inline std::optional<llvm::StringRef> packedMatmulRowRefusal(int64_t m,
                                                             int64_t n) {
  if (m > kMaxPackedMatmulRows)
    return "row count above 2^20";
  if (m * n > kMaxPackedMatmulOutputs)
    return "rows times columns above 2^35";
  return std::nullopt;
}

/// Why GGML_OP_MUL_MAT's parameters keep a product off the HIP lowering
/// (MulMatToHip refuses every product with them, whatever its weight);
/// nothing when they are the defaults. |defaultPrecision| is op_params[0] ==
/// GGML_PREC_DEFAULT; |hint| is op_params[1].
inline std::optional<llvm::StringRef>
mulMatParameterRefusal(bool defaultPrecision, int64_t hint) {
  if (!defaultPrecision)
    return "a precision other than the default";
  if (hint != 0)
    return "a nonzero hint";
  return std::nullopt;
}

/// A MUL_MAT by a packed weight, in GGML's terms.
struct PackedMatmulOperands {
  /// The weight's GGML type name.
  llvm::StringRef encoding;
  /// GGML's MUL_MAT parameters: the default precision and a zero hint are
  /// the only ones the lowering takes.
  bool defaultPrecision = true;
  int64_t hint = 0;
  /// GGML extents (ne): the weight [K, N, 1, 1] and the activations
  /// [K, M, 1, 1]. M below zero is a row count known only at run time.
  std::array<int64_t, 4> weight{};
  std::array<int64_t, 4> activations{};
  /// The weight is a model constant read where the model loaded it.
  bool weightIsModelConstant = false;
  /// The weight's rows are whole blocks, back to back, from its start.
  bool weightRowsDense = false;
  /// The activations are F32 rows back to back, and so is the result.
  bool activationsDenseF32 = false;
};

/// Nothing when the product lowers to hip.matmul_packed for a compiler
/// backend that accepts the encoding; otherwise why it does not.
inline std::optional<llvm::StringRef>
packedMatmulRefusal(const PackedMatmulOperands &operands,
                    llvm::function_ref<bool(llvm::StringRef)> accepts) {
  const auto block = getBlockEncoding(operands.encoding);
  if (!block)
    return "not a block encoding";
  if (!accepts(operands.encoding))
    return "no compiler backend lowers the encoding";
  if (std::optional<llvm::StringRef> reason =
          mulMatParameterRefusal(operands.defaultPrecision, operands.hint))
    return reason;
  const int64_t k = operands.weight[0], n = operands.weight[1];
  const int64_t m = operands.activations[1];
  if (k <= 0 || !llvm::isUInt<31>(k))
    return "weight width outside 1..2^31-1";
  if (n <= 0 || n > kMaxPackedMatmulColumns)
    return "output columns outside 1..2^22";
  if (k % block->blockElements != 0)
    return "weight rows are not whole blocks";
  // Compiled launches pass the weight's byte size as a 32-bit kernel
  // argument, which the launcher refuses above 2^31-1.
  const int64_t weightBytes =
      n * (k / block->blockElements) * static_cast<int64_t>(block->blockBytes);
  if (!llvm::isUInt<31>(weightBytes))
    return "weight larger than 2^31-1 bytes";
  if (operands.weight[2] != 1 || operands.weight[3] != 1)
    return "batched weight";
  if (operands.activations[0] != k)
    return "activation width differs from the weight's";
  if (operands.activations[2] != 1 || operands.activations[3] != 1)
    return "batched activations";
  // A negative M is known only at run time: the ggml backend admits each
  // graph's node with its actual row count, so a larger one stays off the
  // compiled split.
  if (m == 0)
    return "no rows";
  if (m > 0)
    if (std::optional<llvm::StringRef> reason = packedMatmulRowRefusal(m, n))
      return reason;
  if (!operands.weightIsModelConstant)
    return "the weight is not a model constant";
  if (!operands.weightRowsDense)
    return "the weight's rows are not dense";
  if (!operands.activationsDenseF32)
    return "the activations or result are not dense F32";
  return std::nullopt;
}

} // namespace mlir::hip

#endif // HIP_CONVERSION_GGMLTOHIP_PACKEDMATMULADMISSION_H
