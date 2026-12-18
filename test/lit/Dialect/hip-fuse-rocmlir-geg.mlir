// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Gemm-pointwise-gemm: two outlined matmul kernels merge into one when the
// first kernel's only result feeds the second gemm's A operand, both gemms
// read a type in gemm-gemm-accel-types, and the shape gates pass.
// An empty type list keeps them apart.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor="arch=gfx1151 gemm-gemm-accel-types=f16,bf16" %s \
// RUN:   | hip-mlir-opt --split-input-file \
// RUN:   | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor %s \
// RUN:   | hip-mlir-opt --split-input-file \
// RUN:   | FileCheck %s --check-prefixes=NOGEG,NOARCH

// A column-vector intermediate (n == 1) passes the gate: one kernel runs
// matmul -> sigmoid -> matmul, and the dispatch reads x and both weights.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[X:.*]]: tensor<512x64xf16>, %[[W0:.*]]: tensor<64x1xf16>, %[[W1:.*]]: tensor<1x32xf16>) -> tensor<512x32xf16>
// CHECK-SAME: rock.arch = "gfx1151"
// CHECK: %[[M0:.*]] = hip.matmul({{.*}}) ins(%[[X]], %[[W0]]
// CHECK: %[[S:.*]] = hip.sigmoid({{.*}}) ins(%[[M0]]
// CHECK: %[[M1:.*]] = hip.matmul({{.*}}) ins(%[[S]], %[[W1]]
// CHECK: return %[[M1]]

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK-SAME: ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<512x64xf16>, tensor<64x1xf16>, tensor<1x32xf16>)
// CHECK-NOT: hip.rocmlir

// NOARCH-NOT: rock.arch
// NOGEG-LABEL: func.func @main_graph
// NOGEG: hip.rocmlir
// NOGEG: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<512x64xf16>,
                      %w0: tensor<64x1xf16>, %w1: tensor<1x32xf16>)
    -> tensor<512x32xf16> {
  %e0 = tensor.empty() : tensor<512x1xf16>
  %m0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<512x64xf16>, tensor<64x1xf16>)
      outs(%e0 : tensor<512x1xf16>) : tensor<512x1xf16>
  %se = tensor.empty() : tensor<512x1xf16>
  %s = hip.sigmoid(%ctx) ins(%m0 : tensor<512x1xf16>)
      outs(%se : tensor<512x1xf16>) : tensor<512x1xf16>
  %e1 = tensor.empty() : tensor<512x32xf16>
  %m1 = hip.matmul(%ctx) ins(%s, %w1 : tensor<512x1xf16>, tensor<1x32xf16>)
      outs(%e1 : tensor<512x32xf16>) : tensor<512x32xf16>
  return %m1 : tensor<512x32xf16>
}

// -----

// The gate reads the matmul's transB: B stored as [n, k] = [1, 64] is still a
// column-vector intermediate (n == 1), so the pair merges.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: tensor<1x64xf16>
// CHECK: hip.matmul
// CHECK-SAME: transB = 1
// CHECK: hip.sigmoid
// CHECK: hip.matmul
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK-NOT: hip.rocmlir

// NOGEG-LABEL: func.func @main_graph
// NOGEG: hip.rocmlir
// NOGEG: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<512x64xf16>,
                      %w0: tensor<1x64xf16>, %w1: tensor<1x32xf16>)
    -> tensor<512x32xf16> {
  %e0 = tensor.empty() : tensor<512x1xf16>
  %m0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<512x64xf16>, tensor<1x64xf16>)
      outs(%e0 : tensor<512x1xf16>) {transA = 0 : i64, transB = 1 : i64}
      : tensor<512x1xf16>
  %se = tensor.empty() : tensor<512x1xf16>
  %s = hip.sigmoid(%ctx) ins(%m0 : tensor<512x1xf16>)
      outs(%se : tensor<512x1xf16>) : tensor<512x1xf16>
  %e1 = tensor.empty() : tensor<512x32xf16>
  %m1 = hip.matmul(%ctx) ins(%s, %w1 : tensor<512x1xf16>, tensor<1x32xf16>)
      outs(%e1 : tensor<512x32xf16>) : tensor<512x32xf16>
  return %m1 : tensor<512x32xf16>
}

// -----

// A wide intermediate (n = 64) fails the gate: the m x n tile is cheap to
// round-trip, so the kernels stay apart.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<512x64xf16>,
                      %w0: tensor<64x64xf16>, %w1: tensor<64x32xf16>)
    -> tensor<512x32xf16> {
  %e0 = tensor.empty() : tensor<512x64xf16>
  %m0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<512x64xf16>, tensor<64x64xf16>)
      outs(%e0 : tensor<512x64xf16>) : tensor<512x64xf16>
  %e1 = tensor.empty() : tensor<512x32xf16>
  %m1 = hip.matmul(%ctx) ins(%m0, %w1 : tensor<512x64xf16>, tensor<64x32xf16>)
      outs(%e1 : tensor<512x32xf16>) : tensor<512x32xf16>
  return %m1 : tensor<512x32xf16>
}

// -----

// f32 is not in gemm-gemm-accel-types, so an fp32 pair stays apart.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<512x64xf32>,
                      %w0: tensor<64x1xf32>, %w1: tensor<1x32xf32>)
    -> tensor<512x32xf32> {
  %e0 = tensor.empty() : tensor<512x1xf32>
  %m0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<512x64xf32>, tensor<64x1xf32>)
      outs(%e0 : tensor<512x1xf32>) : tensor<512x1xf32>
  %e1 = tensor.empty() : tensor<512x32xf32>
  %m1 = hip.matmul(%ctx) ins(%m0, %w1 : tensor<512x1xf32>, tensor<1x32xf32>)
      outs(%e1 : tensor<512x32xf32>) : tensor<512x32xf32>
  return %m1 : tensor<512x32xf32>
}

// -----

// The first kernel's result has a second reader, so it must still be written
// out and the kernels stay apart.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<512x64xf16>,
                      %w0: tensor<64x1xf16>, %w1: tensor<1x32xf16>)
    -> (tensor<512x32xf16>, tensor<512x1xf16>) {
  %e0 = tensor.empty() : tensor<512x1xf16>
  %m0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<512x64xf16>, tensor<64x1xf16>)
      outs(%e0 : tensor<512x1xf16>) : tensor<512x1xf16>
  %e1 = tensor.empty() : tensor<512x32xf16>
  %m1 = hip.matmul(%ctx) ins(%m0, %w1 : tensor<512x1xf16>, tensor<1x32xf16>)
      outs(%e1 : tensor<512x32xf16>) : tensor<512x32xf16>
  return %m1, %m0 : tensor<512x32xf16>, tensor<512x1xf16>
}

// -----

// A reshape that only regroups the rows (batch and m) may sit between the
// gemms, as in a 2-D gemm whose result feeds a batched matmul.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: hip.matmul
// CHECK: tensor.expand_shape
// CHECK: hip.matmul
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK-NOT: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<512x64xf16>,
                      %w0: tensor<64x1xf16>, %w1: tensor<1x32xf16>)
    -> tensor<2x256x32xf16> {
  %e0 = tensor.empty() : tensor<512x1xf16>
  %m0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<512x64xf16>, tensor<64x1xf16>)
      outs(%e0 : tensor<512x1xf16>) : tensor<512x1xf16>
  %r = tensor.expand_shape %m0 [[0, 1], [2]] output_shape [2, 256, 1]
      : tensor<512x1xf16> into tensor<2x256x1xf16>
  %e1 = tensor.empty() : tensor<2x256x32xf16>
  %m1 = hip.matmul(%ctx) ins(%r, %w1 : tensor<2x256x1xf16>, tensor<1x32xf16>)
      outs(%e1 : tensor<2x256x32xf16>) : tensor<2x256x32xf16>
  return %m1 : tensor<2x256x32xf16>
}

// -----

// A transpose between the gemms would turn the first gemm's n into the second
// gemm's rows, which rocMLIR's gemm-elementwise-gemm cannot express.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<256x64xf16>,
                      %w0: tensor<64x1xf16>, %w1: tensor<256x32xf16>)
    -> tensor<1x32xf16> {
  %e0 = tensor.empty() : tensor<256x1xf16>
  %m0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<256x64xf16>, tensor<64x1xf16>)
      outs(%e0 : tensor<256x1xf16>) : tensor<256x1xf16>
  %te = tensor.empty() : tensor<1x256xf16>
  %t = hip.transpose(%ctx) ins(%m0 : tensor<256x1xf16>)
      outs(%te : tensor<1x256xf16>) {perm = [1, 0]} : tensor<1x256xf16>
  %e1 = tensor.empty() : tensor<1x32xf16>
  %m1 = hip.matmul(%ctx) ins(%t, %w1 : tensor<1x256xf16>, tensor<256x32xf16>)
      outs(%e1 : tensor<1x32xf16>) : tensor<1x32xf16>
  return %m1 : tensor<1x32xf16>
}

// -----

// A hip.swish between the gemms links them the same as a hip.sigmoid.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: hip.matmul
// CHECK: hip.swish
// CHECK: hip.matmul
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK-NOT: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<512x64xf16>,
                      %w0: tensor<64x1xf16>, %w1: tensor<1x32xf16>)
    -> tensor<512x32xf16> {
  %e0 = tensor.empty() : tensor<512x1xf16>
  %m0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<512x64xf16>, tensor<64x1xf16>)
      outs(%e0 : tensor<512x1xf16>) : tensor<512x1xf16>
  %se = tensor.empty() : tensor<512x1xf16>
  %s = hip.swish(%ctx) ins(%m0 : tensor<512x1xf16>)
      outs(%se : tensor<512x1xf16>) {alpha = 1.702 : f64} : tensor<512x1xf16>
  %e1 = tensor.empty() : tensor<512x32xf16>
  %m1 = hip.matmul(%ctx) ins(%s, %w1 : tensor<512x1xf16>, tensor<1x32xf16>)
      outs(%e1 : tensor<512x32xf16>) : tensor<512x32xf16>
  return %m1 : tensor<512x32xf16>
}

// -----

// A static crop of the second gemm's result, which the anchor fusion takes
// into that kernel's epilogue, stays outside the merged kernel: it stores the
// uncropped value and the crop reads it.

// CHECK-LABEL: func.func @mlir_matmul_sigmoid_matmul_{{[0-9]+}}
// CHECK-SAME: -> tensor<512x32xf16>
// CHECK-NOT: tensor.extract_slice
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[R:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_sigmoid_matmul_{{[0-9]+}}
// CHECK-SAME: : tensor<512x32xf16>
// CHECK: %[[C:.*]] = tensor.extract_slice %[[R]][1, 0] [510, 32] [1, 1]
// CHECK-NOT: hip.rocmlir
// CHECK: return %[[C]]

// NOGEG-LABEL: func.func @main_graph
// NOGEG: hip.rocmlir
// NOGEG: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<512x64xf16>,
                      %w0: tensor<64x1xf16>, %w1: tensor<1x32xf16>)
    -> tensor<510x32xf16> {
  %e0 = tensor.empty() : tensor<512x1xf16>
  %m0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<512x64xf16>, tensor<64x1xf16>)
      outs(%e0 : tensor<512x1xf16>) : tensor<512x1xf16>
  %se = tensor.empty() : tensor<512x1xf16>
  %s = hip.sigmoid(%ctx) ins(%m0 : tensor<512x1xf16>)
      outs(%se : tensor<512x1xf16>) : tensor<512x1xf16>
  %e1 = tensor.empty() : tensor<512x32xf16>
  %m1 = hip.matmul(%ctx) ins(%s, %w1 : tensor<512x1xf16>, tensor<1x32xf16>)
      outs(%e1 : tensor<512x32xf16>) : tensor<512x32xf16>
  %c = tensor.extract_slice %m1[1, 0] [510, 32] [1, 1]
      : tensor<512x32xf16> to tensor<510x32xf16>
  return %c : tensor<510x32xf16>
}
