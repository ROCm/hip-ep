// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-rocmlir-max-pool-as-views rewrites a channels-last max pool (transpose
// to NCHW, hip.pool, transpose back) whose window tiles the input into
// unit-stride views of the input and the pool's reduction over them: from the
// pool's seed, a hip.less and a hip.where per view, which skip a NaN as the
// pool does. The FUSE run checks that the fusion then runs the views and the
// reduction in one kernel.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-max-pool-as-views %s \
// RUN:   | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion %s \
// RUN:   | FileCheck %s --check-prefix=FUSE

// A 2x2 window with stride 2. The f32 seed is -FLT_MAX.

// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x8x6x16xf32>)
// CHECK-NOT: hip.transpose
// CHECK-NOT: hip.pool
// CHECK: %[[E:.*]] = tensor.expand_shape %[[X]] {{\[}}[0], [1, 2], [3, 4], [5]] output_shape [2, 4, 2, 3, 2, 16] : tensor<2x8x6x16xf32> into tensor<2x4x2x3x2x16xf32>
// CHECK: %[[SEED:.*]] = hip.constant {value = dense<-3.4028{{[0-9]*}}E+38> : tensor<f32>} : tensor<f32>
// CHECK: %[[S00:.*]] = tensor.extract_slice %[[E]][0, 0, 0, 0, 0, 0] [2, 4, 1, 3, 1, 16] [1, 1, 1, 1, 1, 1]
// CHECK: %[[V00:.*]] = tensor.collapse_shape %[[S00]] {{\[}}[0], [1, 2], [3, 4], [5]] : tensor<2x4x1x3x1x16xf32> into tensor<2x4x3x16xf32>
// CHECK: %[[C0:.*]] = hip.less(%[[CTX]]) ins(%[[SEED]], %[[V00]] : tensor<f32>, tensor<2x4x3x16xf32>)
// CHECK-SAME: tensor<2x4x3x16xi1>
// CHECK: %[[M0:.*]] = hip.where(%[[CTX]]) ins(%[[C0]], %[[V00]], %[[SEED]] :
// CHECK: %[[S01:.*]] = tensor.extract_slice %[[E]][0, 0, 0, 0, 1, 0] [2, 4, 1, 3, 1, 16]
// CHECK: %[[V01:.*]] = tensor.collapse_shape %[[S01]]
// CHECK: %[[C1:.*]] = hip.less(%[[CTX]]) ins(%[[M0]], %[[V01]] :
// CHECK: %[[M1:.*]] = hip.where(%[[CTX]]) ins(%[[C1]], %[[V01]], %[[M0]] :
// CHECK: %[[S10:.*]] = tensor.extract_slice %[[E]][0, 0, 1, 0, 0, 0] [2, 4, 1, 3, 1, 16]
// CHECK: %[[V10:.*]] = tensor.collapse_shape %[[S10]]
// CHECK: %[[C2:.*]] = hip.less(%[[CTX]]) ins(%[[M1]], %[[V10]] :
// CHECK: %[[M2:.*]] = hip.where(%[[CTX]]) ins(%[[C2]], %[[V10]], %[[M1]] :
// CHECK: %[[S11:.*]] = tensor.extract_slice %[[E]][0, 0, 1, 0, 1, 0] [2, 4, 1, 3, 1, 16]
// CHECK: %[[V11:.*]] = tensor.collapse_shape %[[S11]]
// CHECK: %[[C3:.*]] = hip.less(%[[CTX]]) ins(%[[M2]], %[[V11]] :
// CHECK: %[[M3:.*]] = hip.where(%[[CTX]]) ins(%[[C3]], %[[V11]], %[[M2]] :
// CHECK-NOT: hip.transpose
// CHECK-NOT: hip.pool
// CHECK: return %[[M3]] : tensor<2x4x3x16xf32>

// FUSE-LABEL: func.func @mlir_
// FUSE-COUNT-4: hip.where
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.transpose
// FUSE-NOT: hip.pool
// FUSE: hip.rocmlir
// FUSE-NOT: hip.transpose
// FUSE-NOT: hip.pool
// FUSE: return

func.func @main_graph(%ctx: !hip.context, %x: tensor<2x8x6x16xf32>)
    -> tensor<2x4x3x16xf32> {
  %e0 = tensor.empty() : tensor<2x16x8x6xf32>
  %t = hip.transpose(%ctx) ins(%x : tensor<2x8x6x16xf32>)
      outs(%e0 : tensor<2x16x8x6xf32>) {perm = [0, 3, 1, 2]}
      : tensor<2x16x8x6xf32>
  %e1 = tensor.empty() : tensor<2x16x4x3xf32>
  %p = hip.pool(%ctx) ins(%t : tensor<2x16x8x6xf32>)
      outs(%e1 : tensor<2x16x4x3xf32>) {ceil_mode = 0 : i64,
      dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0],
      pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]}
      : tensor<2x16x4x3xf32>
  %e2 = tensor.empty() : tensor<2x4x3x16xf32>
  %y = hip.transpose(%ctx) ins(%p : tensor<2x16x4x3xf32>)
      outs(%e2 : tensor<2x4x3x16xf32>) {perm = [0, 2, 3, 1]}
      : tensor<2x4x3x16xf32>
  return %y : tensor<2x4x3x16xf32>
}

// -----

// The pooled tensor is a slice of a fused projection, flattened and regrouped
// into windows. The views expand the slice itself through [8, 8, 1, 2, 4],
// the shape that both the slice and the windows group, so no view collapses
// the slice to fewer dims.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[Q:.*]] = tensor.extract_slice %{{.*}}[0, 0, 0, 0, 0] [4, 64, 1, 2, 4] [1, 1, 1, 1, 1] : tensor<4x64x3x2x4xf32> to tensor<4x64x1x2x4xf32>
// CHECK: %[[E:.*]] = tensor.expand_shape %[[Q]] {{\[}}[0], [1, 2, 3, 4], [5], [6], [7]] output_shape [4, 4, 2, 4, 2, 1, 2, 4] : tensor<4x64x1x2x4xf32> into tensor<4x4x2x4x2x1x2x4xf32>
// CHECK: %[[S:.*]] = tensor.extract_slice %[[E]][0, 0, 0, 0, 1, 0, 0, 0] [4, 4, 1, 4, 1, 1, 2, 4] [1, 1, 1, 1, 1, 1, 1, 1]
// CHECK: tensor.collapse_shape %[[S]] {{\[}}[0], [1, 2], [3, 4], [5, 6, 7]] : tensor<4x4x1x4x1x1x2x4xf32> into tensor<4x4x4x8xf32>
// CHECK-COUNT-3: hip.where
// CHECK-NOT: hip.pool

func.func @main_graph(%ctx: !hip.context, %qkv: tensor<4x64x3x2x4xf32>)
    -> tensor<4x4x4x8xf32> {
  %q = tensor.extract_slice %qkv[0, 0, 0, 0, 0] [4, 64, 1, 2, 4] [1, 1, 1, 1, 1]
      : tensor<4x64x3x2x4xf32> to tensor<4x64x1x2x4xf32>
  %flat = tensor.collapse_shape %q [[0, 1, 2, 3, 4]]
      : tensor<4x64x1x2x4xf32> into tensor<2048xf32>
  %x = tensor.expand_shape %flat [[0, 1, 2, 3]] output_shape [4, 8, 8, 8]
      : tensor<2048xf32> into tensor<4x8x8x8xf32>
  %e0 = tensor.empty() : tensor<4x8x8x8xf32>
  %t = hip.transpose(%ctx) ins(%x : tensor<4x8x8x8xf32>)
      outs(%e0 : tensor<4x8x8x8xf32>) {perm = [0, 3, 1, 2]}
      : tensor<4x8x8x8xf32>
  %e1 = tensor.empty() : tensor<4x8x4x4xf32>
  %p = hip.pool(%ctx) ins(%t : tensor<4x8x8x8xf32>)
      outs(%e1 : tensor<4x8x4x4xf32>) {ceil_mode = 0 : i64,
      dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0],
      pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]}
      : tensor<4x8x4x4xf32>
  %e2 = tensor.empty() : tensor<4x4x4x8xf32>
  %y = hip.transpose(%ctx) ins(%p : tensor<4x8x4x4xf32>)
      outs(%e2 : tensor<4x4x4x8xf32>) {perm = [0, 2, 3, 1]}
      : tensor<4x4x4x8xf32>
  return %y : tensor<4x4x4x8xf32>
}

// -----

// The NCHW tensor has another reader, so its transpose stays; the pool still
// reads the channels-last input. A 1x2 window takes two offsets. -FLT_MAX
// rounds to -inf in f16, as it does when the pool stores its result.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[T:.*]] = hip.transpose
// CHECK-NOT: hip.pool
// CHECK: hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
// CHECK-COUNT-2: tensor.extract_slice
// CHECK: hip.where
// CHECK-NOT: hip.where
// CHECK: return %{{.*}}, %[[T]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x4x8xf16>)
    -> (tensor<1x4x2x8xf16>, tensor<1x8x4x4xf16>) {
  %e0 = tensor.empty() : tensor<1x8x4x4xf16>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x4x4x8xf16>)
      outs(%e0 : tensor<1x8x4x4xf16>) {perm = [0, 3, 1, 2]}
      : tensor<1x8x4x4xf16>
  %e1 = tensor.empty() : tensor<1x8x4x2xf16>
  %p = hip.pool(%ctx) ins(%t : tensor<1x8x4x4xf16>)
      outs(%e1 : tensor<1x8x4x2xf16>) {ceil_mode = 0 : i64,
      dilations = [1, 1], kernel_shape = [1, 2], pads = [0, 0, 0, 0],
      pool_mode = 1 : i64, storage_order = 0 : i64, strides = [1, 2]}
      : tensor<1x8x4x2xf16>
  %e2 = tensor.empty() : tensor<1x4x2x8xf16>
  %y = hip.transpose(%ctx) ins(%p : tensor<1x8x4x2xf16>)
      outs(%e2 : tensor<1x4x2x8xf16>) {perm = [0, 2, 3, 1]}
      : tensor<1x4x2x8xf16>
  return %y, %t : tensor<1x4x2x8xf16>, tensor<1x8x4x4xf16>
}

// -----

// Overlapping windows (kernel 3, stride 2) read elements twice: unchanged.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.transpose
// CHECK: hip.pool
// CHECK: hip.transpose
// CHECK-NOT: hip.where

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x9x9x8xf32>)
    -> tensor<1x4x4x8xf32> {
  %e0 = tensor.empty() : tensor<1x8x9x9xf32>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x9x9x8xf32>)
      outs(%e0 : tensor<1x8x9x9xf32>) {perm = [0, 3, 1, 2]}
      : tensor<1x8x9x9xf32>
  %e1 = tensor.empty() : tensor<1x8x4x4xf32>
  %p = hip.pool(%ctx) ins(%t : tensor<1x8x9x9xf32>)
      outs(%e1 : tensor<1x8x4x4xf32>) {ceil_mode = 0 : i64,
      dilations = [1, 1], kernel_shape = [3, 3], pads = [0, 0, 0, 0],
      pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]}
      : tensor<1x8x4x4xf32>
  %e2 = tensor.empty() : tensor<1x4x4x8xf32>
  %y = hip.transpose(%ctx) ins(%p : tensor<1x8x4x4xf32>)
      outs(%e2 : tensor<1x4x4x8xf32>) {perm = [0, 2, 3, 1]}
      : tensor<1x4x4x8xf32>
  return %y : tensor<1x4x4x8xf32>
}

// -----

// ceil_mode with a kernel that does not divide W adds a partial window:
// unchanged.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.pool
// CHECK-NOT: hip.where

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x5x8xf32>)
    -> tensor<1x2x3x8xf32> {
  %e0 = tensor.empty() : tensor<1x8x4x5xf32>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x4x5x8xf32>)
      outs(%e0 : tensor<1x8x4x5xf32>) {perm = [0, 3, 1, 2]}
      : tensor<1x8x4x5xf32>
  %e1 = tensor.empty() : tensor<1x8x2x3xf32>
  %p = hip.pool(%ctx) ins(%t : tensor<1x8x4x5xf32>)
      outs(%e1 : tensor<1x8x2x3xf32>) {ceil_mode = 1 : i64,
      dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0],
      pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]}
      : tensor<1x8x2x3xf32>
  %e2 = tensor.empty() : tensor<1x2x3x8xf32>
  %y = hip.transpose(%ctx) ins(%p : tensor<1x8x2x3xf32>)
      outs(%e2 : tensor<1x2x3x8xf32>) {perm = [0, 2, 3, 1]}
      : tensor<1x2x3x8xf32>
  return %y : tensor<1x2x3x8xf32>
}

// -----

// An NCHW pool with no transposes around it, as a CNN has: unchanged.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.pool
// CHECK-NOT: hip.where

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf32>)
    -> tensor<1x8x2x2xf32> {
  %e1 = tensor.empty() : tensor<1x8x2x2xf32>
  %p = hip.pool(%ctx) ins(%x : tensor<1x8x4x4xf32>)
      outs(%e1 : tensor<1x8x2x2xf32>) {ceil_mode = 0 : i64,
      dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0],
      pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]}
      : tensor<1x8x2x2xf32>
  return %p : tensor<1x8x2x2xf32>
}

// -----

// f64 is not a kernel type, and the pool has a host kernel for it: unchanged.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.transpose
// CHECK: hip.pool
// CHECK: hip.transpose
// CHECK-NOT: hip.where

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x4x8xf64>)
    -> tensor<1x2x2x8xf64> {
  %e0 = tensor.empty() : tensor<1x8x4x4xf64>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x4x4x8xf64>)
      outs(%e0 : tensor<1x8x4x4xf64>) {perm = [0, 3, 1, 2]}
      : tensor<1x8x4x4xf64>
  %e1 = tensor.empty() : tensor<1x8x2x2xf64>
  %p = hip.pool(%ctx) ins(%t : tensor<1x8x4x4xf64>)
      outs(%e1 : tensor<1x8x2x2xf64>) {ceil_mode = 0 : i64,
      dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0],
      pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]}
      : tensor<1x8x2x2xf64>
  %e2 = tensor.empty() : tensor<1x2x2x8xf64>
  %y = hip.transpose(%ctx) ins(%p : tensor<1x8x2x2xf64>)
      outs(%e2 : tensor<1x2x2x8xf64>) {perm = [0, 2, 3, 1]}
      : tensor<1x2x2x8xf64>
  return %y : tensor<1x2x2x8xf64>
}

// -----

// An empty batch has no window to regroup: unchanged.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.transpose
// CHECK: hip.pool
// CHECK: hip.transpose
// CHECK-NOT: hip.where

func.func @main_graph(%ctx: !hip.context, %x: tensor<0x4x4x8xf32>)
    -> tensor<0x2x2x8xf32> {
  %e0 = tensor.empty() : tensor<0x8x4x4xf32>
  %t = hip.transpose(%ctx) ins(%x : tensor<0x4x4x8xf32>)
      outs(%e0 : tensor<0x8x4x4xf32>) {perm = [0, 3, 1, 2]}
      : tensor<0x8x4x4xf32>
  %e1 = tensor.empty() : tensor<0x8x2x2xf32>
  %p = hip.pool(%ctx) ins(%t : tensor<0x8x4x4xf32>)
      outs(%e1 : tensor<0x8x2x2xf32>) {ceil_mode = 0 : i64,
      dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0],
      pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]}
      : tensor<0x8x2x2xf32>
  %e2 = tensor.empty() : tensor<0x2x2x8xf32>
  %y = hip.transpose(%ctx) ins(%p : tensor<0x8x2x2xf32>)
      outs(%e2 : tensor<0x2x2x8xf32>) {perm = [0, 2, 3, 1]}
      : tensor<0x2x2x8xf32>
  return %y : tensor<0x2x2x8xf32>
}
