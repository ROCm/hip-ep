/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- decompose_constant_pow.hpp - constant-exponent hip.pow -------------===//
//
// Rewrite hip.pow with a constant exponent into ops that keep the sign of a
// negative base (correct for every input sign in the ordinary range, but not
// bit-identical to hip.pow in rounding, special values and overflow). Integer
// powers multiply by squaring:
//
//   hip.pow {0}    -> a fill of ones at any rank: hip.expand of a rank-0 one
//                     (rank >= 2: into the destination collapsed to 1-D, then
//                     expanded back to the result shape)
//   hip.pow {1}    -> x
//   hip.pow {2}    -> x2 = hip.mul(x, x)
//   hip.pow {3}    -> hip.mul(x2, x)
//   hip.pow {5}    -> x4 = hip.mul(x2, x2); hip.mul(x4, x)
//   hip.pow {16}   -> four squarings
//   hip.pow {-3}   -> hip.reciprocal(hip.pow {3})
//   hip.pow {0.5}  -> hip.sqrt(x)
//   hip.pow {-0.5} -> hip.reciprocal(hip.sqrt(x))
//
// Any other exponent stays hip.pow, which lowers to powf.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace mlir::hip::normalize {

void populateDecomposeConstantPowPattern(RewritePatternSet &patterns);

} // namespace mlir::hip::normalize
