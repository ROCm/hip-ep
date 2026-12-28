// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// rocMLIR's blockwise load rejects f64, so an f64 dot stays on hipBLASLt and
// an f64 cast stays a HIP cast. The second hip-mlir-opt re-verifies the
// outlined kernels.
//
// These cases pin that behavior. They do not isolate the f64 gates in
// FuseRocMlirAnchor.cpp and RocMlirFusionPredicates.h: with both gates
// disabled, each shape below still stays out of the kernel, because the
// anchor and elementwise planners reject f64 on their own. The cast gate
// covers isFusablePointwise (gemm-gemm, hoisting, sibling merge, Winograd
// readers), not the elementwise grouping: an f16 -> f64 -> f16 cast chain in
// front of an f16 matmul still joins its kernel.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor %s \
// RUN:   | hip-mlir-opt --split-input-file \
// RUN:   | FileCheck %s

// An f64 matmul is not an anchor: nothing is outlined.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: hip.matmul
// CHECK-SAME: tensor<4x8xf64>
// CHECK-NOT: func.func @mlir_
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xf64>,
                      %w: tensor<8x16xf64>) -> tensor<4x16xf64> {
  %e = tensor.empty() : tensor<4x16xf64>
  %m = hip.matmul(%ctx) ins(%x, %w : tensor<4x8xf64>, tensor<8x16xf64>)
      outs(%e : tensor<4x16xf64>) : tensor<4x16xf64>
  return %m : tensor<4x16xf64>
}

// -----

// A cast from f64 stays outside, so the kernel takes its f32 result.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%{{[a-z0-9]+}}: tensor<4x8xf32>, %{{[a-z0-9]+}}: tensor<8x16xf32>)
// CHECK-NOT: hip.cast
// CHECK: hip.matmul

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[CAST:.*]] = hip.cast({{.*}}) ins(%{{.*}} : tensor<4x8xf64>)
// CHECK: hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins(%[[CAST]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xf64>,
                      %w: tensor<8x16xf32>) -> tensor<4x16xf32> {
  %fe = tensor.empty() : tensor<4x8xf32>
  %f = hip.cast(%ctx) ins(%x : tensor<4x8xf64>)
      outs(%fe : tensor<4x8xf32>) {to = 1 : i64} : tensor<4x8xf32>
  %e = tensor.empty() : tensor<4x16xf32>
  %m = hip.matmul(%ctx) ins(%f, %w : tensor<4x8xf32>, tensor<8x16xf32>)
      outs(%e : tensor<4x16xf32>) : tensor<4x16xf32>
  return %m : tensor<4x16xf32>
}

// -----

// Nor does a cast to f64 join the kernel: it ends the forward chain.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<4x16xf32>
// CHECK-NOT: hip.cast

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K:.*]] = hip.rocmlir
// CHECK: hip.cast({{.*}}) ins(%[[K]] : tensor<4x16xf32>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xf32>,
                      %w: tensor<8x16xf32>) -> tensor<4x16xf64> {
  %e = tensor.empty() : tensor<4x16xf32>
  %m = hip.matmul(%ctx) ins(%x, %w : tensor<4x8xf32>, tensor<8x16xf32>)
      outs(%e : tensor<4x16xf32>) : tensor<4x16xf32>
  %de = tensor.empty() : tensor<4x16xf64>
  %d = hip.cast(%ctx) ins(%m : tensor<4x16xf32>)
      outs(%de : tensor<4x16xf64>) {to = 11 : i64} : tensor<4x16xf64>
  return %d : tensor<4x16xf64>
}
