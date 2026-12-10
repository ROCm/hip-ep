// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// UNSUPPORTED: amdmlss
// RUN: not hip-mlir-opt %s \
// RUN:     --pass-pipeline='builtin.module(func.func(hip-convert-conv-to-winograd))' \
// RUN:     2>&1 | FileCheck %s

// Without AMDMLSS the pass cannot select a kernel, and fails rather than
// leaving the convolutions it was asked to convert.

// CHECK: hip-convert-conv-to-winograd needs a build with HIPDNN_EP_ENABLE_AMDMLSS=ON
func.func @conv(%ctx: !hip.context, %x: tensor<1x64x56x56xf32>,
                %w: tensor<64x64x3x3xf32>) -> tensor<1x64x56x56xf32> {
  %init = tensor.empty() : tensor<1x64x56x56xf32>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<1x64x56x56xf32>,
                          tensor<64x64x3x3xf32>)
      outs(%init : tensor<1x64x56x56xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1} : tensor<1x64x56x56xf32>
  return %y : tensor<1x64x56x56xf32>
}
