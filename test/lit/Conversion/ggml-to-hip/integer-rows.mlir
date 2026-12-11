// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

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
