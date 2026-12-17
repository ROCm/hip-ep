// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// f32 attention without matrix acceleration merges only when its head dims are
// at most attention-f32-max-head-dim: the merged f32 kernel spills registers
// with wider heads and loses to the unfused gemms and softmax. Both chains
// here have scores of 1x2x64x64 f32 (32768 bytes), past the 32767-byte cutoff,
// so only the head dim differs: the first has head dim 64, the second head dim
// 96. A limit of 0 sets none, and f32 in gemm-gemm-accel-types is never
// limited.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="gemm-gemm-accel-types=f16 attention-f32-min-score-bytes=32767 attention-f32-max-head-dim=64" %s \
// RUN:   | FileCheck %s --check-prefix=LIMIT64
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="gemm-gemm-accel-types=f16 attention-f32-min-score-bytes=32767 attention-f32-max-head-dim=95" %s \
// RUN:   | FileCheck %s --check-prefix=LIMIT64
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="gemm-gemm-accel-types=f16 attention-f32-min-score-bytes=32767 attention-f32-max-head-dim=96" %s \
// RUN:   | FileCheck %s --check-prefix=NOLIMIT
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="gemm-gemm-accel-types=f16 attention-f32-min-score-bytes=32767" %s \
// RUN:   | FileCheck %s --check-prefix=NOLIMIT
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="gemm-gemm-accel-types=f16,f32 attention-f32-max-head-dim=64" %s \
// RUN:   | FileCheck %s --check-prefix=NOLIMIT

// The head dim 64 chain merges in every run.
// LIMIT64: func.func @mlir_matmul_miopen.softmax_matmul_
// LIMIT64-LABEL: func.func @main_graph
// LIMIT64-NOT: hip.miopen.softmax
// LIMIT64: hip.rocmlir({{.*}}) @mlir_matmul_miopen.softmax_matmul_
// LIMIT64-NOT: hip.rocmlir(
// The head dim 96 chain stays apart under a limit of 64 or 95.
// LIMIT64-LABEL: func.func @main_graph
// LIMIT64: hip.rocmlir(
// LIMIT64: hip.miopen.softmax
// LIMIT64: hip.rocmlir(
// LIMIT64-NOT: hip.rocmlir(

// NOLIMIT: func.func @mlir_matmul_miopen.softmax_matmul_
// NOLIMIT-LABEL: func.func @main_graph
// NOLIMIT-NOT: hip.miopen.softmax
// NOLIMIT: hip.rocmlir({{.*}}) @mlir_matmul_miopen.softmax_matmul_
// NOLIMIT-NOT: hip.rocmlir(
// NOLIMIT: func.func @mlir_matmul_miopen.softmax_matmul_
// NOLIMIT-LABEL: func.func @main_graph
// NOLIMIT-NOT: hip.miopen.softmax
// NOLIMIT: hip.rocmlir({{.*}}) @mlir_matmul_miopen.softmax_matmul_
// NOLIMIT-NOT: hip.rocmlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x2x64x64xf32>,
                      %k: tensor<1x2x64x64xf32>, %v: tensor<1x2x64x64xf32>)
    -> tensor<1x2x64x64xf32> {
  %e0 = tensor.empty() : tensor<1x2x64x64xf32>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<1x2x64x64xf32>, tensor<1x2x64x64xf32>)
      outs(%e0 : tensor<1x2x64x64xf32>) : tensor<1x2x64x64xf32>
  %e2 = tensor.empty() : tensor<1x2x64x64xf32>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x64x64xf32>)
      outs(%e2 : tensor<1x2x64x64xf32>) -> tensor<1x2x64x64xf32>
  %e3 = tensor.empty() : tensor<1x2x64x64xf32>
  %y = hip.matmul(%ctx) ins(%p, %v : tensor<1x2x64x64xf32>, tensor<1x2x64x64xf32>)
      outs(%e3 : tensor<1x2x64x64xf32>) : tensor<1x2x64x64xf32>
  return %y : tensor<1x2x64x64xf32>
}

// -----

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x2x64x96xf32>,
                      %k: tensor<1x2x96x64xf32>, %v: tensor<1x2x64x96xf32>)
    -> tensor<1x2x64x96xf32> {
  %e0 = tensor.empty() : tensor<1x2x64x64xf32>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<1x2x64x96xf32>, tensor<1x2x96x64xf32>)
      outs(%e0 : tensor<1x2x64x64xf32>) : tensor<1x2x64x64xf32>
  %e2 = tensor.empty() : tensor<1x2x64x64xf32>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x64x64xf32>)
      outs(%e2 : tensor<1x2x64x64xf32>) -> tensor<1x2x64x64xf32>
  %e3 = tensor.empty() : tensor<1x2x64x96xf32>
  %y = hip.matmul(%ctx) ins(%p, %v : tensor<1x2x64x64xf32>, tensor<1x2x64x96xf32>)
      outs(%e3 : tensor<1x2x64x96xf32>) : tensor<1x2x64x96xf32>
  return %y : tensor<1x2x64x96xf32>
}
