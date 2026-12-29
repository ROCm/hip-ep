// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// Rows of a cache's first columns (an indexer's keys beside its pooled ones
// in one row), as many as a vector of four indices: the rows gathered whole,
// then their columns sliced - the gather and the slice of the static four
// rows the result has.

#cache = #ggml.layout<ne = [8, 16, 1, 1], nb = [2, 16, 256, 256], offset = 0>
#columns = #ggml.layout<ne = [4, 16, 1, 1], nb = [2, 16, 256, 256], offset = 0>
#indices = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>
#rows = #ggml.layout<ne = [4, 4, 1, 1], nb = [4, 16, 64, 64], offset = 0>

// CHECK-LABEL: func.func @column_rows(
// CHECK: %[[INIT:.*]] = tensor.empty() : tensor<1x1x4x8xf16>
// CHECK: %[[WHOLE:.*]] = hip.gather({{.*}}) outs(%[[INIT]] : tensor<1x1x4x8xf16>)
// CHECK: tensor.extract_slice %[[WHOLE]][0, 0, 0, 0] [1, 1, 4, 4] [1, 1, 1, 1] : tensor<1x1x4x8xf16> to tensor<1x1x4x4xf16>
// CHECK: hip.cast
// CHECK-NOT: ggml.
func.func @column_rows(%cache: tensor<1x1x16x8xf16, #cache>,
                       %ids: tensor<1x1x1x4xi32, #indices>)
    -> tensor<1x1x4x4xf32, #rows> {
  %columns = ggml.view %cache
      : (tensor<1x1x16x8xf16, #cache>) -> tensor<1x1x16x4xf16, #columns>
  %rows = ggml.get_rows %columns, %ids
      : (tensor<1x1x16x4xf16, #columns>, tensor<1x1x1x4xi32, #indices>)
      -> tensor<1x1x4x4xf32, #rows>
  return %rows : tensor<1x1x4x4xf32, #rows>
}
