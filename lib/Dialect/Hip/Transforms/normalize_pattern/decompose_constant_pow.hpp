/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- decompose_constant_pow.hpp - constant-exponent hip.pow -------------===//
//
// Rewrite a constant-exponent hip.pow into hip.mul, hip.sqrt, hip.reciprocal
// or a fill of ones; the hip-normalize pass description has the rules.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace mlir::hip::normalize {

void populateDecomposeConstantPowPattern(RewritePatternSet &patterns);

} // namespace mlir::hip::normalize
