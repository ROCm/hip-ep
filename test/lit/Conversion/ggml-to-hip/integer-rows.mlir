// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// I32 rows by one vector of indices (the positions of the rows a step keeps
// past a layer that prunes them): hip.gather, which moves elements of any
// width.
// CHECK-LABEL: func.func @main_graph(
// CHECK: hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x6x1xi32>, tensor<2xi32>)
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x2x1xi32>)
// CHECK-NOT: ggml.

#positions = #ggml.layout<ne = [1, 6, 1, 1], nb = [4, 4, 24, 24], offset = 0>
#ids = #ggml.layout<ne = [2, 1, 1, 1], nb = [4, 8, 8, 8], offset = 0>
#kept = #ggml.layout<ne = [1, 2, 1, 1], nb = [4, 4, 8, 8], offset = 0>

func.func @main_graph(%positions: tensor<1x1x6x1xi32, #positions>,
                      %ids: tensor<1x1x1x2xi32, #ids>) -> tensor<1x1x2x1xi32, #kept> {
  %r = ggml.get_rows %positions, %ids : (tensor<1x1x6x1xi32, #positions>, tensor<1x1x1x2xi32, #ids>) -> tensor<1x1x2x1xi32, #kept>
  return %r : tensor<1x1x2x1xi32, #kept>
}

// -----

// F16 rows (a cache's) by one vector of indices, which GGML hands back as F32:
// gathered as they are, then cast.
// CHECK-LABEL: func.func @half_rows(
// CHECK: %[[ROWS:.*]] = hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x6x4xf16>, tensor<2xi32>)
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x2x4xf16>)
// CHECK: hip.cast(%{{.*}}) ins(%[[ROWS]] : tensor<1x1x2x4xf16>) outs(%{{.*}} : tensor<1x1x2x4xf32>)
// CHECK-NOT: ggml.

#cache = #ggml.layout<ne = [4, 6, 1, 1], nb = [2, 8, 48, 48], offset = 0>
#ids = #ggml.layout<ne = [2, 1, 1, 1], nb = [4, 8, 8, 8], offset = 0>
#rows = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>

func.func @half_rows(%cache: tensor<1x1x6x4xf16, #cache>,
                     %ids: tensor<1x1x1x2xi32, #ids>) -> tensor<1x1x2x4xf32, #rows> {
  %r = ggml.get_rows %cache, %ids : (tensor<1x1x6x4xf16, #cache>, tensor<1x1x1x2xi32, #ids>) -> tensor<1x1x2x4xf32, #rows>
  return %r : tensor<1x1x2x4xf32, #rows>
}
