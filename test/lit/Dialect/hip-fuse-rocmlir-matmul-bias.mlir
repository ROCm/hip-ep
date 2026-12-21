// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// HipToTosa cannot convert a hip.matmul with a bias, because tosa.matmul has
// none. The rocMLIR anchor planning therefore leaves such a matmul as a HIP
// op, which lowers through hipBLASLt, instead of outlining a kernel that would
// fail legalization. A matmul without a bias is still outlined.
//
// The anchor pass only plans main_graph, so every case uses that name.

// RUN: hip-mlir-opt --split-input-file --hip-fuse-rocmlir-anchor %s \
// RUN:   | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-fusion-transform \
// RUN:   --hip-rocmlir-fusion %s | FileCheck %s --check-prefix=FUSED

// The bias fusion turns matmul + add into one biased matmul, which stays a
// HIP op under the full rocMLIR fusion. Only the second RUN line checks this
// case.

// FUSED-LABEL: func.func @main_graph
// FUSED:         hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<4x8xf32>, tensor<8x6xf32>, tensor<6xf32>)
// FUSED-NOT:     hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %a: tensor<4x8xf32>,
                      %w: tensor<8x6xf32>, %bias: tensor<6xf32>)
    -> tensor<4x6xf32> {
  %e0 = tensor.empty() : tensor<4x6xf32>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<4x8xf32>, tensor<8x6xf32>)
      outs(%e0 : tensor<4x6xf32>) : tensor<4x6xf32>
  %e1 = tensor.empty() : tensor<4x6xf32>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<4x6xf32>, tensor<6xf32>)
      outs(%e1 : tensor<4x6xf32>) -> tensor<4x6xf32>
  return %y : tensor<4x6xf32>
}

// -----

// A matmul that already has a bias is not outlined.

// CHECK-LABEL: func.func @main_graph
// CHECK:         hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<4x8xf32>, tensor<8x6xf32>, tensor<6xf32>)
// CHECK-NOT:     hip.rocmlir
// CHECK-NOT:     func.func @mlir_
func.func @main_graph(%ctx: !hip.context, %a: tensor<4x8xf32>,
                      %w: tensor<8x6xf32>, %bias: tensor<6xf32>)
    -> tensor<4x6xf32> {
  %e = tensor.empty() : tensor<4x6xf32>
  %y = hip.matmul(%ctx) ins(%a, %w, %bias : tensor<4x8xf32>, tensor<8x6xf32>, tensor<6xf32>)
      outs(%e : tensor<4x6xf32>) : tensor<4x6xf32>
  return %y : tensor<4x6xf32>
}

// -----

// Control: the same matmul without a bias is outlined into a kernel, so the
// cases above are not passing because nothing is ever outlined.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK:         hip.matmul
// FUSED-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-LABEL: func.func @main_graph
// CHECK:         hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %a: tensor<4x8xf32>,
                      %w: tensor<8x6xf32>) -> tensor<4x6xf32> {
  %e = tensor.empty() : tensor<4x6xf32>
  %y = hip.matmul(%ctx) ins(%a, %w : tensor<4x8xf32>, tensor<8x6xf32>)
      outs(%e : tensor<4x6xf32>) : tensor<4x6xf32>
  return %y : tensor<4x6xf32>
}
