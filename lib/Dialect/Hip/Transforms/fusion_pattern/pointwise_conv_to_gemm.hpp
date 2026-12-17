/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- pointwise_conv_to_gemm.hpp - 1x1 hip.conv as a GEMM ----------------===//
//
// A 2-D `hip.conv` with a 1x1 kernel, no padding, one group, a batch of 1 and a
// constant f32 filter is a matrix product over the channels. rocMLIR reads a
// convolution's filter through a transposed (OIHW) view, which costs a lot when
// the filter is larger than the caches (resnet50 layer4.0 downsample: 328 us
// against 43 us for MIGraphX). As a GEMM the filter is stored once as [C, M],
// the layout the GEMM streams, and a stride becomes a strided slice of the
// input.
//
// Only convs whose filter is not dwarfed by their activations are taken: the
// GEMM form costs a transpose of the result, which the activation-heavy 1x1
// convs of a detector backbone do not earn back (see the cutoff in the .cpp).
//
// Declining is always safe: `hip.conv` has a runtime for every shape it can
// hold. Applied by `hip-conv-to-gemm` only, i.e. by the rocMLIR flow's head;
// the default flow keeps its library convolutions for 1x1 (see the note on the
// unit-kernel guard in patch_embed_conv_to_gemm.cpp).
//
// Before/After IR: pointwise_conv_to_gemm.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populatePointwiseConvToGemmPattern(mlir::RewritePatternSet &patterns,
                                        mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
