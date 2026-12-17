// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: not hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s

// An unfold whose result has fewer windows than GGML's grid (2 x 2 of a
// [1, 3, 4, 6] input by 2x2 windows, which is 2 x 3): not lowered, rather
// than leave a column of windows out.

#kernel = #ggml.layout<ne = [2, 2, 3, 2], nb = [2, 4, 8, 24], offset = 0>
#image = #ggml.layout<ne = [6, 4, 3, 1], nb = [4, 24, 96, 288], offset = 0>
#cols = #ggml.layout<ne = [12, 2, 2, 1], nb = [2, 24, 48, 96], offset = 0>

// CHECK: error: 'ggml.im2col' op HIP lowering requires a static grid of GGML's H / KH x W / KW windows
// CHECK-NOT: hip.transpose
func.func @short_grid(%kernel: tensor<2x3x2x2xf16, #kernel>,
                      %image: tensor<1x3x4x6xf32, #image>) -> tensor<1x2x2x12xf16, #cols> {
  %c = ggml.im2col %kernel, %image {stride0 = 2 : i64, stride1 = 2 : i64,
                                    padding0 = 0 : i64, padding1 = 0 : i64,
                                    dilation0 = 1 : i64, dilation1 = 1 : i64,
                                    two_dimensional = 1 : i64}
    : (tensor<2x3x2x2xf16, #kernel>, tensor<1x3x4x6xf32, #image>) -> tensor<1x2x2x12xf16, #cols>
  return %c : tensor<1x2x2x12xf16, #cols>
}
