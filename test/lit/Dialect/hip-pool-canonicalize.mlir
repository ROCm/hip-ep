// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --canonicalize %s | FileCheck %s

// What this file tests
// --------------------
// `PoolOp::getCanonicalizationPatterns`: an average hip.pool whose one window
// covers the whole input becomes hip.reduce_mean over the spatial dims, and a
// max pool of a max pool becomes one max pool (the cases at the end). See
// lib/Dialect/Hip/IR/HipPoolCanonicalize.cpp.
//
// A global average pool (squeeze-and-excitation, a classifier head) is often
// spelled as a pool with kernel = input extent, or with a larger kernel and
// ceil_mode. Either way the result is the mean of the H * W inputs, which the
// reduction computes in one pass. The negative cases are windows that do not
// cover the input, padding (it changes the count_include_pad divisor), other
// pool modes, and inputs the rewrite cannot prove or reduce_mean cannot take.

module {
  // --------------------------------------------------------------------------
  // Kernel = input extent, dynamic batch, f16: the init is reused.
  // --------------------------------------------------------------------------
  func.func @whole_input(%ctx: !hip.context, %x: tensor<?x96x56x56xf16>,
      %init: tensor<?x96x1x1xf16>) -> tensor<?x96x1x1xf16> {
    %y = hip.pool(%ctx) ins(%x : tensor<?x96x56x56xf16>)
        outs(%init : tensor<?x96x1x1xf16>)
        {pool_mode = 0 : i64, kernel_shape = [56, 56], strides = [56, 56],
         pads = [0, 0, 0, 0], dilations = [1, 1], ceil_mode = 0 : i64,
         storage_order = 0 : i64, count_include_pad = 1 : i64}
        : tensor<?x96x1x1xf16>
    return %y : tensor<?x96x1x1xf16>
  }

  // CHECK-LABEL: func.func @whole_input
  // CHECK-SAME: %[[X:[^:]*]]: tensor<?x96x56x56xf16>, %[[I:[^:]*]]: tensor<?x96x1x1xf16>
  // CHECK: %[[AXES:.*]] = arith.constant dense<[2, 3]> : tensor<2xi64>
  // CHECK: %[[Y:.*]] = hip.reduce_mean(%{{.*}}) ins(%[[X]], %[[AXES]] : tensor<?x96x56x56xf16>, tensor<2xi64>) outs(%[[I]] : tensor<?x96x1x1xf16>)
  // keepdims = 1 and noop_with_empty_axes = 0 are the defaults, not printed.
  // CHECK-SAME: {reduced_axes = array<i64: 2, 3>}
  // CHECK-NOT: hip.pool
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // Kernel larger than the input (ceil_mode, count_include_pad = 1): still
  // the mean of the 7 x 7 inputs, the divisor ONNX Runtime and PyTorch use.
  // --------------------------------------------------------------------------
  func.func @kernel_larger_than_input(%ctx: !hip.context,
      %x: tensor<1x1280x7x7xf16>) -> tensor<1x1280x1x1xf16> {
    %init = tensor.empty() : tensor<1x1280x1x1xf16>
    %y = hip.pool(%ctx) ins(%x : tensor<1x1280x7x7xf16>)
        outs(%init : tensor<1x1280x1x1xf16>)
        {pool_mode = 0 : i64, kernel_shape = [1280, 1280],
         strides = [1280, 1280], pads = [0, 0, 0, 0], dilations = [1, 1],
         ceil_mode = 1 : i64, storage_order = 0 : i64,
         count_include_pad = 1 : i64} : tensor<1x1280x1x1xf16>
    return %y : tensor<1x1280x1x1xf16>
  }

  // CHECK-LABEL: func.func @kernel_larger_than_input
  // CHECK: hip.reduce_mean
  // CHECK-SAME: reduced_axes = array<i64: 2, 3>
  // CHECK-NOT: hip.pool

  // --------------------------------------------------------------------------
  // One spatial axis, f32, count_include_pad = 0.
  // --------------------------------------------------------------------------
  func.func @whole_input_1d(%ctx: !hip.context, %x: tensor<2x8x16xf32>)
      -> tensor<2x8x1xf32> {
    %init = tensor.empty() : tensor<2x8x1xf32>
    %y = hip.pool(%ctx) ins(%x : tensor<2x8x16xf32>)
        outs(%init : tensor<2x8x1xf32>)
        {pool_mode = 0 : i64, kernel_shape = [16], strides = [1],
         pads = [0, 0], dilations = [1], ceil_mode = 0 : i64,
         storage_order = 0 : i64} : tensor<2x8x1xf32>
    return %y : tensor<2x8x1xf32>
  }

  // CHECK-LABEL: func.func @whole_input_1d
  // CHECK: %[[AXES:.*]] = arith.constant dense<2> : tensor<1xi64>
  // CHECK: hip.reduce_mean(%{{.*}}) ins(%{{.*}}, %[[AXES]] : tensor<2x8x16xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<2x8x1xf32>)
  // CHECK-SAME: reduced_axes = array<i64: 2>
  // CHECK-NOT: hip.pool

  // --------------------------------------------------------------------------
  // Must stay a pool: a window smaller than the input, a padded whole-input
  // window, a max pool, a dynamic spatial extent, bf16, and a dilated window.
  // --------------------------------------------------------------------------
  func.func @partial_window(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>)
      -> tensor<1x4x2x2xf16> {
    %init = tensor.empty() : tensor<1x4x2x2xf16>
    %y = hip.pool(%ctx) ins(%x : tensor<1x4x8x8xf16>)
        outs(%init : tensor<1x4x2x2xf16>)
        {pool_mode = 0 : i64, kernel_shape = [4, 4], strides = [4, 4],
         pads = [0, 0, 0, 0], dilations = [1, 1], ceil_mode = 0 : i64,
         storage_order = 0 : i64} : tensor<1x4x2x2xf16>
    return %y : tensor<1x4x2x2xf16>
  }

  // CHECK-LABEL: func.func @partial_window
  // CHECK: hip.pool
  // CHECK-NOT: hip.reduce_mean

  func.func @padded(%ctx: !hip.context, %x: tensor<1x4x6x6xf16>)
      -> tensor<1x4x1x1xf16> {
    %init = tensor.empty() : tensor<1x4x1x1xf16>
    %y = hip.pool(%ctx) ins(%x : tensor<1x4x6x6xf16>)
        outs(%init : tensor<1x4x1x1xf16>)
        {pool_mode = 0 : i64, kernel_shape = [8, 8], strides = [8, 8],
         pads = [1, 1, 1, 1], dilations = [1, 1], ceil_mode = 0 : i64,
         storage_order = 0 : i64, count_include_pad = 1 : i64}
        : tensor<1x4x1x1xf16>
    return %y : tensor<1x4x1x1xf16>
  }

  // CHECK-LABEL: func.func @padded
  // CHECK: hip.pool
  // CHECK-NOT: hip.reduce_mean

  func.func @max_pool(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>)
      -> tensor<1x4x1x1xf16> {
    %init = tensor.empty() : tensor<1x4x1x1xf16>
    %y = hip.pool(%ctx) ins(%x : tensor<1x4x8x8xf16>)
        outs(%init : tensor<1x4x1x1xf16>)
        {pool_mode = 1 : i64, kernel_shape = [8, 8], strides = [8, 8],
         pads = [0, 0, 0, 0], dilations = [1, 1], ceil_mode = 0 : i64,
         storage_order = 0 : i64} : tensor<1x4x1x1xf16>
    return %y : tensor<1x4x1x1xf16>
  }

  // CHECK-LABEL: func.func @max_pool
  // CHECK: hip.pool
  // CHECK-NOT: hip.reduce_mean

  func.func @dynamic_spatial(%ctx: !hip.context, %x: tensor<1x4x?x8xf16>,
      %init: tensor<1x4x1x1xf16>) -> tensor<1x4x1x1xf16> {
    %y = hip.pool(%ctx) ins(%x : tensor<1x4x?x8xf16>)
        outs(%init : tensor<1x4x1x1xf16>)
        {pool_mode = 0 : i64, kernel_shape = [8, 8], strides = [8, 8],
         pads = [0, 0, 0, 0], dilations = [1, 1], ceil_mode = 0 : i64,
         storage_order = 0 : i64} : tensor<1x4x1x1xf16>
    return %y : tensor<1x4x1x1xf16>
  }

  // CHECK-LABEL: func.func @dynamic_spatial
  // CHECK: hip.pool
  // CHECK-NOT: hip.reduce_mean

  func.func @bf16(%ctx: !hip.context, %x: tensor<1x4x8x8xbf16>)
      -> tensor<1x4x1x1xbf16> {
    %init = tensor.empty() : tensor<1x4x1x1xbf16>
    %y = hip.pool(%ctx) ins(%x : tensor<1x4x8x8xbf16>)
        outs(%init : tensor<1x4x1x1xbf16>)
        {pool_mode = 0 : i64, kernel_shape = [8, 8], strides = [8, 8],
         pads = [0, 0, 0, 0], dilations = [1, 1], ceil_mode = 0 : i64,
         storage_order = 0 : i64} : tensor<1x4x1x1xbf16>
    return %y : tensor<1x4x1x1xbf16>
  }

  // CHECK-LABEL: func.func @bf16
  // CHECK: hip.pool
  // CHECK-NOT: hip.reduce_mean

  func.func @dilated(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>)
      -> tensor<1x4x1x1xf16> {
    %init = tensor.empty() : tensor<1x4x1x1xf16>
    %y = hip.pool(%ctx) ins(%x : tensor<1x4x8x8xf16>)
        outs(%init : tensor<1x4x1x1xf16>)
        {pool_mode = 0 : i64, kernel_shape = [8, 8], strides = [8, 8],
         pads = [0, 0, 0, 0], dilations = [2, 2], ceil_mode = 1 : i64,
         storage_order = 0 : i64} : tensor<1x4x1x1xf16>
    return %y : tensor<1x4x1x1xf16>
  }

  // CHECK-LABEL: func.func @dilated
  // CHECK: hip.pool
  // CHECK-NOT: hip.reduce_mean

  // --------------------------------------------------------------------------
  // Max pool of a max pool.
  // --------------------------------------------------------------------------
  // 2x2 / 2 twice: one 4x4 / 4 pool on the input, into the outer init.
  func.func @max_of_max(%ctx: !hip.context, %x: tensor<1x8x32x32xf16>)
      -> tensor<1x8x8x8xf16> {
    %i0 = tensor.empty() : tensor<1x8x16x16xf16>
    %p = hip.pool(%ctx) ins(%x : tensor<1x8x32x32xf16>) outs(%i0 : tensor<1x8x16x16xf16>)
        {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x8x16x16xf16>
    %i1 = tensor.empty() : tensor<1x8x8x8xf16>
    %y = hip.pool(%ctx) ins(%p : tensor<1x8x16x16xf16>) outs(%i1 : tensor<1x8x8x8xf16>)
        {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x8x8x8xf16>
    return %y : tensor<1x8x8x8xf16>
  }

  // CHECK-LABEL: func.func @max_of_max
  // CHECK-SAME: %[[X:[^:]*]]: tensor<1x8x32x32xf16>
  // CHECK: %[[Y:.*]] = hip.pool(%{{.*}}) ins(%[[X]] : tensor<1x8x32x32xf16>) outs(%{{.*}} : tensor<1x8x8x8xf16>)
  // CHECK-SAME: kernel_shape = [4, 4]
  // CHECK-SAME: pads = [0, 0, 0, 0]
  // CHECK-SAME: strides = [4, 4]
  // CHECK-NOT: hip.pool
  // CHECK: return %[[Y]]

  // An overlapping 3x3 / 2 inner pool: kernel 3 + (2 - 1) * 2 = 5, stride 4.
  func.func @overlapping_inner(%ctx: !hip.context, %x: tensor<1x4x33x33xf32>)
      -> tensor<1x4x8x8xf32> {
    %i0 = tensor.empty() : tensor<1x4x16x16xf32>
    %p = hip.pool(%ctx) ins(%x : tensor<1x4x33x33xf32>) outs(%i0 : tensor<1x4x16x16xf32>)
        {pool_mode = 1 : i64, kernel_shape = [3, 3], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x16x16xf32>
    %i1 = tensor.empty() : tensor<1x4x8x8xf32>
    %y = hip.pool(%ctx) ins(%p : tensor<1x4x16x16xf32>) outs(%i1 : tensor<1x4x8x8xf32>)
        {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x8x8xf32>
    return %y : tensor<1x4x8x8xf32>
  }

  // CHECK-LABEL: func.func @overlapping_inner
  // CHECK: hip.pool(%{{.*}}) ins(%{{.*}} : tensor<1x4x33x33xf32>) outs(%{{.*}} : tensor<1x4x8x8xf32>)
  // CHECK-SAME: kernel_shape = [5, 5]
  // CHECK-SAME: strides = [4, 4]
  // CHECK-NOT: hip.pool

  // Stride 1 with padding, 1-D: kernels 3 and 3 with pads 1 become kernel 5
  // with pads 2.
  func.func @same_1d(%ctx: !hip.context, %x: tensor<2x4x20xf32>)
      -> tensor<2x4x20xf32> {
    %i0 = tensor.empty() : tensor<2x4x20xf32>
    %p = hip.pool(%ctx) ins(%x : tensor<2x4x20xf32>) outs(%i0 : tensor<2x4x20xf32>)
        {pool_mode = 1 : i64, kernel_shape = [3], strides = [1], pads = [1, 1],
         dilations = [1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<2x4x20xf32>
    %i1 = tensor.empty() : tensor<2x4x20xf32>
    %y = hip.pool(%ctx) ins(%p : tensor<2x4x20xf32>) outs(%i1 : tensor<2x4x20xf32>)
        {pool_mode = 1 : i64, kernel_shape = [3], strides = [1], pads = [1, 1],
         dilations = [1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<2x4x20xf32>
    return %y : tensor<2x4x20xf32>
  }

  // CHECK-LABEL: func.func @same_1d
  // CHECK: hip.pool(%{{.*}}) ins(%{{.*}} : tensor<2x4x20xf32>)
  // CHECK-SAME: kernel_shape = [5]
  // CHECK-SAME: pads = [2, 2]
  // CHECK-NOT: hip.pool

  // KEEP: two 3x3 stride-1 pools; the 5x5 window would read 25 elements per
  // output against 9 + 9 and the intermediate (an SPPF-style chain).
  func.func @same_2d_kept(%ctx: !hip.context, %x: tensor<1x4x20x20xf32>)
      -> tensor<1x4x20x20xf32> {
    %i0 = tensor.empty() : tensor<1x4x20x20xf32>
    %p = hip.pool(%ctx) ins(%x : tensor<1x4x20x20xf32>) outs(%i0 : tensor<1x4x20x20xf32>)
        {pool_mode = 1 : i64, kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x20x20xf32>
    %i1 = tensor.empty() : tensor<1x4x20x20xf32>
    %y = hip.pool(%ctx) ins(%p : tensor<1x4x20x20xf32>) outs(%i1 : tensor<1x4x20x20xf32>)
        {pool_mode = 1 : i64, kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x20x20xf32>
    return %y : tensor<1x4x20x20xf32>
  }

  // CHECK-LABEL: func.func @same_2d_kept
  // CHECK-COUNT-2: hip.pool

  // KEEP: the inner pool result is also returned.
  func.func @inner_read_twice(%ctx: !hip.context, %x: tensor<1x8x32x32xf16>)
      -> (tensor<1x8x8x8xf16>, tensor<1x8x16x16xf16>) {
    %i0 = tensor.empty() : tensor<1x8x16x16xf16>
    %p = hip.pool(%ctx) ins(%x : tensor<1x8x32x32xf16>) outs(%i0 : tensor<1x8x16x16xf16>)
        {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x8x16x16xf16>
    %i1 = tensor.empty() : tensor<1x8x8x8xf16>
    %y = hip.pool(%ctx) ins(%p : tensor<1x8x16x16xf16>) outs(%i1 : tensor<1x8x8x8xf16>)
        {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x8x8x8xf16>
    return %y, %p : tensor<1x8x8x8xf16>, tensor<1x8x16x16xf16>
  }

  // CHECK-LABEL: func.func @inner_read_twice
  // CHECK-COUNT-2: hip.pool

  // KEEP: padding with a stride of 2, whose windows do not compose.
  func.func @padded_strided_kept(%ctx: !hip.context, %x: tensor<1x4x16x16xf32>)
      -> tensor<1x4x4x4xf32> {
    %i0 = tensor.empty() : tensor<1x4x8x8xf32>
    %p = hip.pool(%ctx) ins(%x : tensor<1x4x16x16xf32>) outs(%i0 : tensor<1x4x8x8xf32>)
        {pool_mode = 1 : i64, kernel_shape = [3, 3], strides = [2, 2], pads = [1, 1, 1, 1],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x8x8xf32>
    %i1 = tensor.empty() : tensor<1x4x4x4xf32>
    %y = hip.pool(%ctx) ins(%p : tensor<1x4x8x8xf32>) outs(%i1 : tensor<1x4x4x4xf32>)
        {pool_mode = 1 : i64, kernel_shape = [3, 3], strides = [2, 2], pads = [1, 1, 1, 1],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x4x4xf32>
    return %y : tensor<1x4x4x4xf32>
  }

  // CHECK-LABEL: func.func @padded_strided_kept
  // CHECK-COUNT-2: hip.pool

  // KEEP: a 1x1 / 2 inner pool skips input that a merged window would read.
  func.func @skipping_inner_kept(%ctx: !hip.context, %x: tensor<1x4x16x16xf32>)
      -> tensor<1x4x4x4xf32> {
    %i0 = tensor.empty() : tensor<1x4x8x8xf32>
    %p = hip.pool(%ctx) ins(%x : tensor<1x4x16x16xf32>) outs(%i0 : tensor<1x4x8x8xf32>)
        {pool_mode = 1 : i64, kernel_shape = [1, 1], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x8x8xf32>
    %i1 = tensor.empty() : tensor<1x4x4x4xf32>
    %y = hip.pool(%ctx) ins(%p : tensor<1x4x8x8xf32>) outs(%i1 : tensor<1x4x4x4xf32>)
        {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x4x4xf32>
    return %y : tensor<1x4x4x4xf32>
  }

  // CHECK-LABEL: func.func @skipping_inner_kept
  // CHECK-COUNT-2: hip.pool

  // KEEP: a 4x4 / 4 pool and a 2x2 / 2 pool would merge into an 8x8 window,
  // which the small-window kernel of the two does not take.
  // CHECK-LABEL: func.func @merged_window_too_large_kept
  // CHECK: %[[P:.*]] = hip.pool
  // CHECK-SAME: kernel_shape = [4, 4]
  // CHECK: hip.pool(%{{.*}}) ins(%[[P]] :
  // CHECK-SAME: kernel_shape = [2, 2]
  func.func @merged_window_too_large_kept(%ctx: !hip.context, %x: tensor<1x4x64x64xf32>)
      -> tensor<1x4x8x8xf32> {
    %i0 = tensor.empty() : tensor<1x4x16x16xf32>
    %p = hip.pool(%ctx) ins(%x : tensor<1x4x64x64xf32>) outs(%i0 : tensor<1x4x16x16xf32>)
        {pool_mode = 1 : i64, kernel_shape = [4, 4], strides = [4, 4], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x16x16xf32>
    %i1 = tensor.empty() : tensor<1x4x8x8xf32>
    %y = hip.pool(%ctx) ins(%p : tensor<1x4x16x16xf32>) outs(%i1 : tensor<1x4x8x8xf32>)
        {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x8x8xf32>
    return %y : tensor<1x4x8x8xf32>
  }

  // KEEP: the inner pool has quantized I/O and requantizes its result, so the
  // outer pool does not read the maximum of the input codes.
  // CHECK-LABEL: func.func @quantized_io_inner_kept
  // CHECK: %[[P:.*]] = hip.pool
  // CHECK-SAME: qdq_input_scale
  // CHECK: hip.pool(%{{.*}}) ins(%[[P]] :
  func.func @quantized_io_inner_kept(%ctx: !hip.context, %x: tensor<1x4x16x16xui8>)
      -> tensor<1x4x4x4xui8> {
    %i0 = tensor.empty() : tensor<1x4x8x8xui8>
    %p = hip.pool(%ctx) ins(%x : tensor<1x4x16x16xui8>) outs(%i0 : tensor<1x4x8x8xui8>)
        {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64,
         qdq_input_scale = 5.000000e-02 : f32, qdq_input_zp = 128 : i64,
         qdq_output_scale = 2.500000e-02 : f32, qdq_output_zp = 0 : i64}
        : tensor<1x4x8x8xui8>
    %i1 = tensor.empty() : tensor<1x4x4x4xui8>
    %y = hip.pool(%ctx) ins(%p : tensor<1x4x8x8xui8>) outs(%i1 : tensor<1x4x4x4xui8>)
        {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x4x4xui8>
    return %y : tensor<1x4x4x4xui8>
  }

  // KEEP: a 2x2 / 2 pool and a 1x2 / (1, 2) pool would merge into a 2x4
  // window, which is not square.
  // CHECK-LABEL: func.func @merged_window_not_square_kept
  // CHECK: %[[P:.*]] = hip.pool
  // CHECK-SAME: kernel_shape = [2, 2]
  // CHECK: hip.pool(%{{.*}}) ins(%[[P]] :
  // CHECK-SAME: kernel_shape = [1, 2]
  func.func @merged_window_not_square_kept(%ctx: !hip.context, %x: tensor<1x4x32x32xf32>)
      -> tensor<1x4x16x8xf32> {
    %i0 = tensor.empty() : tensor<1x4x16x16xf32>
    %p = hip.pool(%ctx) ins(%x : tensor<1x4x32x32xf32>) outs(%i0 : tensor<1x4x16x16xf32>)
        {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x16x16xf32>
    %i1 = tensor.empty() : tensor<1x4x16x8xf32>
    %y = hip.pool(%ctx) ins(%p : tensor<1x4x16x16xf32>) outs(%i1 : tensor<1x4x16x8xf32>)
        {pool_mode = 1 : i64, kernel_shape = [1, 2], strides = [1, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], ceil_mode = 0 : i64, storage_order = 0 : i64}
        : tensor<1x4x16x8xf32>
    return %y : tensor<1x4x16x8xf32>
  }
}
