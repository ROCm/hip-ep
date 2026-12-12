/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- gated_delta_net_f16_gates.hpp - GDN reads its fp16 gates -----------===//
//
// Exported GatedDeltaNet layers widen the fp16 decay and beta projections to
// fp32 with a Cast each. Widening fp16 is exact, and the kernel converts an
// fp16 gate to fp32 on load, so hip.gated_delta_net can read the fp16 values
// directly; at decode that removes two launches per layer.
//
// Fires when both decay and beta are hip.cast results widening f16 to f32.
// A cast left with only tensor.dim users is removed.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateGatedDeltaNetF16GatesPattern(mlir::RewritePatternSet &patterns,
                                          mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
