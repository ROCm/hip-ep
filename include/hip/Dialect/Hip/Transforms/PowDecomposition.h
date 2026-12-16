/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- PowDecomposition.h - constant-exponent pow rule --------------------===//
//
// The single rule that turns a constant exponent into multiplies, a square
// root and a reciprocal. It is shared by the ONNX `PowDecompose` pattern
// (onnx.Pow, before lowering) and the `hip-decompose-pow` pass (hip.pow).
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_HIP_TRANSFORMS_POWDECOMPOSITION_H
#define HIP_DIALECT_HIP_TRANSFORMS_POWDECOMPOSITION_H

#include <cmath>
#include <cstdint>
#include <optional>

namespace mlir::hip {

/// Largest |n| of an integer exponent computed as a chain of multiplies.
/// Real models only use small integer powers (2 for variance, 3 for the
/// tanh-Gelu chain), so the cap keeps the IR bounded.
inline constexpr int64_t kMaxPowUnroll = 16;

/// x^e as R(S(x)^power): S is hip.sqrt when `sqrt`, R is hip.reciprocal when
/// `reciprocal`, and ^power is a chain of `power - 1` multiplies.
struct PowDecomposition {
  int64_t power; // >= 1
  bool sqrt;
  bool reciprocal;
  bool isIdentity() const { return power == 1 && !sqrt && !reciprocal; }
};

/// The rule shared by onnx.Pow (PowDecompose) and hip.pow (hip-decompose-pow):
/// +-0.5 -> {1, true, e < 0}; an integer n with 1 <= |n| <= kMaxPowUnroll
/// -> {|n|, false, n < 0}; nullopt otherwise (0, non-finite, |n| > 16, other
/// fractions), which keeps hip.pow.
inline std::optional<PowDecomposition> decomposePowExponent(double exponent) {
  if (exponent == 0.5 || exponent == -0.5)
    return PowDecomposition{1, true, exponent < 0};
  if (!std::isfinite(exponent) || exponent != std::trunc(exponent))
    return std::nullopt;
  double magnitude = std::fabs(exponent);
  if (magnitude < 1.0 || magnitude > static_cast<double>(kMaxPowUnroll))
    return std::nullopt;
  return PowDecomposition{static_cast<int64_t>(magnitude), false,
                          exponent < 0};
}

} // namespace mlir::hip

#endif // HIP_DIALECT_HIP_TRANSFORMS_POWDECOMPOSITION_H
