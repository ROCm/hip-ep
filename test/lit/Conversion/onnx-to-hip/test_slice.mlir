// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Verify the two ONNX Slice lowering paths:
//
//   1. SliceDecompose (preferred) — all slice params are compile-time
//      constants, so onnx.Slice is rewritten to a zero-cost
//      tensor.extract_slice, plus hip.reverse for a negative step on a static
//      axis. A dynamic sliced axis takes its clamped bounds from tensor.dim.
//   2. SliceToHip (fallback) — non-constant indices, a negative step or an
//      empty slice on a dynamic axis, fall through to a native hip.slice op.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // Test 1: classic prefix slice (axis 0, [1:3], stride 1) — decomposes to
  // tensor.extract_slice.
  func.func @test_slice_decompose_simple(%input: tensor<4x6xf32>) -> tensor<2x6xf32> {
    // CHECK-LABEL: func.func @test_slice_decompose_simple
    %starts = arith.constant dense<[1]> : tensor<1xi64>
    %ends   = arith.constant dense<[3]> : tensor<1xi64>
    %axes   = arith.constant dense<[0]> : tensor<1xi64>
    %steps  = arith.constant dense<[1]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<4x6xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<2x6xf32>

    // CHECK-NOT: onnx.Slice
    // CHECK-NOT: hip.slice
    // CHECK: tensor.extract_slice {{.*}}[1, 0] [2, 6] [1, 1]

    return %r : tensor<2x6xf32>
  }

  // Test 2: per-axis slice with stride > 1 — still decomposes (extract_slice
  // supports strides).
  func.func @test_slice_decompose_stride(%input: tensor<2x4xf32>) -> tensor<1x2xf32> {
    // CHECK-LABEL: func.func @test_slice_decompose_stride
    %starts = arith.constant dense<[1, 0]> : tensor<2xi64>
    %ends   = arith.constant dense<[2, 3]> : tensor<2xi64>
    %axes   = arith.constant dense<[0, 1]> : tensor<2xi64>
    %steps  = arith.constant dense<[1, 2]> : tensor<2xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<2x4xf32>, tensor<2xi64>, tensor<2xi64>,
           tensor<2xi64>, tensor<2xi64>) -> tensor<1x2xf32>

    // CHECK-NOT: onnx.Slice
    // CHECK: tensor.extract_slice {{.*}}[1, 0] [1, 2] [1, 2]

    return %r : tensor<1x2xf32>
  }

  // Test 3: omitted axes / steps — default to all axes, unit stride.
  func.func @test_slice_decompose_default_axes(%input: tensor<4x6xf32>) -> tensor<2x3xf32> {
    // CHECK-LABEL: func.func @test_slice_decompose_default_axes
    %starts = arith.constant dense<[0, 0]> : tensor<2xi64>
    %ends   = arith.constant dense<[2, 3]> : tensor<2xi64>
    %r = "onnx.Slice"(%input, %starts, %ends)
        : (tensor<4x6xf32>, tensor<2xi64>, tensor<2xi64>) -> tensor<2x3xf32>

    // CHECK-NOT: onnx.Slice
    // CHECK: tensor.extract_slice {{.*}}[0, 0] [2, 3] [1, 1]

    return %r : tensor<2x3xf32>
  }

  // Test 4a: a constant flip is the positive-step view of the same elements
  // plus hip.reverse: no hip.slice, so no parameter readback.
  func.func @test_slice_constant_flip(%input: tensor<2x51xf32>) -> tensor<2x51xf32> {
    // CHECK-LABEL: func.func @test_slice_constant_flip
    %starts = arith.constant dense<[-1]> : tensor<1xi64>
    %ends   = arith.constant dense<[-9223372036854775807]> : tensor<1xi64>
    %axes   = arith.constant dense<[1]> : tensor<1xi64>
    %steps  = arith.constant dense<[-1]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<2x51xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<2x51xf32>

    // CHECK-NOT: hip.slice
    // CHECK: %[[INIT:.*]] = tensor.empty() : tensor<2x51xf32>
    // CHECK: hip.reverse(%{{.*}}) ins(%{{.*}} : tensor<2x51xf32>) outs(%[[INIT]] : tensor<2x51xf32>) {axes = [1]}

    return %r : tensor<2x51xf32>
  }

  // Test 4b: step -2 from the end of a length-6 axis selects x[5], x[3], x[1]:
  // the view x[1:6:2] reversed.
  func.func @test_slice_constant_negative_stride(%input: tensor<6x4xf32>) -> tensor<3x4xf32> {
    // CHECK-LABEL: func.func @test_slice_constant_negative_stride
    %starts = arith.constant dense<[5]> : tensor<1xi64>
    %ends   = arith.constant dense<[-9223372036854775807]> : tensor<1xi64>
    %axes   = arith.constant dense<[0]> : tensor<1xi64>
    %steps  = arith.constant dense<[-2]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<6x4xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<3x4xf32>

    // CHECK-NOT: hip.slice
    // CHECK: %[[VIEW:.*]] = tensor.extract_slice %{{.*}}[1, 0] [3, 4] [2, 1]
    // CHECK: hip.reverse(%{{.*}}) ins(%[[VIEW]] : tensor<3x4xf32>) outs(%{{.*}} : tensor<3x4xf32>) {axes = [0]}

    return %r : tensor<3x4xf32>
  }

  // Test 4c: a negative step that keeps one element needs no reverse.
  func.func @test_slice_constant_negative_single(%input: tensor<6xf32>) -> tensor<1xf32> {
    // CHECK-LABEL: func.func @test_slice_constant_negative_single
    %starts = arith.constant dense<[4]> : tensor<1xi64>
    %ends   = arith.constant dense<[3]> : tensor<1xi64>
    %axes   = arith.constant dense<[0]> : tensor<1xi64>
    %steps  = arith.constant dense<[-1]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<6xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<1xf32>

    // CHECK-NOT: hip.slice
    // CHECK-NOT: hip.reverse
    // CHECK: tensor.extract_slice %{{.*}}[4] [1] [1]

    return %r : tensor<1xf32>
  }

  // Test 4: a negative-step slice whose computed size disagrees with the
  // declared result falls through to the native op (hip.slice).
  func.func @test_slice_native_negative_step(%input: tensor<6xf32>) -> tensor<3xf32> {
    // CHECK-LABEL: func.func @test_slice_native_negative_step
    %starts = arith.constant dense<[5]> : tensor<1xi64>
    %ends   = arith.constant dense<[-1]> : tensor<1xi64>
    %axes   = arith.constant dense<[0]> : tensor<1xi64>
    %steps  = arith.constant dense<[-2]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<6xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<3xf32>

    // CHECK-NOT: onnx.Slice
    // CHECK: tensor.empty() : tensor<3xf32>
    // CHECK: hip.slice({{.*}}) ins({{.*}}, {{.*}}, {{.*}} : tensor<6xf32>, tensor<1xi64>, tensor<1xi64>)
    // CHECK-NOT: static_starts

    return %r : tensor<3xf32>
  }

  // Test 4d: a constant flip with the INT64 end sentinel (clamped to -1)
  // resolves at compile time to the full view plus hip.reverse, so no
  // hip.slice is left to read parameters at run time.
  func.func @test_slice_static_flip_sentinel(%input: tensor<4x6xf32>) -> tensor<4x6xf32> {
    // CHECK-LABEL: func.func @test_slice_static_flip_sentinel
    %starts = arith.constant dense<[-1]> : tensor<1xi64>
    %ends   = arith.constant dense<[-9223372036854775807]> : tensor<1xi64>
    %axes   = arith.constant dense<[1]> : tensor<1xi64>
    %steps  = arith.constant dense<[-1]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<4x6xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<4x6xf32>

    // CHECK-NOT: hip.slice
    // CHECK: %[[VIEW:.*]] = tensor.extract_slice %{{.*}}[0, 0] [4, 6] [1, 1]
    // CHECK: hip.reverse(%{{.*}}) ins(%[[VIEW]] : tensor<4x6xf32>) outs(%{{.*}} : tensor<4x6xf32>) {axes = [1]}

    return %r : tensor<4x6xf32>
  }

  // Test 4e: a constant flip over an empty axis selects nothing, so the
  // result is an empty tensor: no kernel and no runtime slice.
  func.func @test_slice_flip_empty_axis(%input: tensor<4x0xf32>) -> tensor<4x0xf32> {
    // CHECK-LABEL: func.func @test_slice_flip_empty_axis
    %starts = arith.constant dense<[-1]> : tensor<1xi64>
    %ends   = arith.constant dense<[-9223372036854775807]> : tensor<1xi64>
    %axes   = arith.constant dense<[1]> : tensor<1xi64>
    %steps  = arith.constant dense<[-1]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<4x0xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<4x0xf32>

    // CHECK-NOT: hip.slice
    // CHECK-NOT: hip.reverse
    // CHECK: tensor.empty() : tensor<4x0xf32>
    // CHECK-NOT: hip.slice
    // CHECK-NOT: hip.reverse

    return %r : tensor<4x0xf32>
  }

  // Test 4f: a step at least as wide as the axis selects one element. A
  // step of -INT64_MAX must not overflow the length computation, and
  // INT64_MIN must not be negated.
  func.func @test_slice_huge_negative_step(%input: tensor<6xf32>)
      -> (tensor<?xf32>, tensor<?xf32>) {
    // CHECK-LABEL: func.func @test_slice_huge_negative_step
    %starts = arith.constant dense<[5]> : tensor<1xi64>
    %ends   = arith.constant dense<[-7]> : tensor<1xi64>
    %axes   = arith.constant dense<[0]> : tensor<1xi64>
    %max    = arith.constant dense<[-9223372036854775807]> : tensor<1xi64>
    %min    = arith.constant dense<[-9223372036854775808]> : tensor<1xi64>
    %a = "onnx.Slice"(%input, %starts, %ends, %axes, %max)
        : (tensor<6xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<?xf32>
    %b = "onnx.Slice"(%input, %starts, %ends, %axes, %min)
        : (tensor<6xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<?xf32>

    // CHECK-NOT: hip.slice
    // CHECK-NOT: hip.reverse
    // CHECK: %[[A:.*]] = tensor.extract_slice %{{.*}}[5] [1] [1] : tensor<6xf32> to tensor<1xf32>
    // CHECK: tensor.cast %[[A]] : tensor<1xf32> to tensor<?xf32>
    // CHECK: %[[B:.*]] = tensor.extract_slice %{{.*}}[5] [1] [1] : tensor<6xf32> to tensor<1xf32>
    // CHECK: tensor.cast %[[B]] : tensor<1xf32> to tensor<?xf32>

    return %a, %b : tensor<?xf32>, tensor<?xf32>
  }

  // Test 4g: a static flip declared with a dynamic result builds the view
  // and reverse with the static shape, then casts to the declared type.
  func.func @test_slice_flip_dynamic_result(%input: tensor<6xf32>) -> tensor<?xf32> {
    // CHECK-LABEL: func.func @test_slice_flip_dynamic_result
    %starts = arith.constant dense<[-1]> : tensor<1xi64>
    %ends   = arith.constant dense<[-9223372036854775807]> : tensor<1xi64>
    %axes   = arith.constant dense<[0]> : tensor<1xi64>
    %steps  = arith.constant dense<[-1]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<6xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<?xf32>

    // CHECK-NOT: hip.slice
    // CHECK: %[[VIEW:.*]] = tensor.extract_slice %{{.*}}[0] [6] [1] : tensor<6xf32> to tensor<6xf32>
    // CHECK: %[[REV:.*]] = hip.reverse(%{{.*}}) ins(%[[VIEW]] : tensor<6xf32>) outs(%{{.*}} : tensor<6xf32>) {axes = [0]}
    // CHECK: tensor.cast %[[REV]] : tensor<6xf32> to tensor<?xf32>

    return %r : tensor<?xf32>
  }

  // Test 4h: the zero-sized dimension is axis 0 and is not sliced, so only
  // the whole-input check makes the result empty.
  func.func @test_slice_zero_sized_unsliced_axis(%input: tensor<0x6xf32>) -> tensor<0x3xf32> {
    // CHECK-LABEL: func.func @test_slice_zero_sized_unsliced_axis
    %starts = arith.constant dense<[-1]> : tensor<1xi64>
    %ends   = arith.constant dense<[-7]> : tensor<1xi64>
    %axes   = arith.constant dense<[1]> : tensor<1xi64>
    %steps  = arith.constant dense<[-2]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<0x6xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<0x3xf32>

    // CHECK-NOT: tensor.extract_slice
    // CHECK-NOT: hip.reverse
    // CHECK: tensor.empty() : tensor<0x3xf32>

    return %r : tensor<0x3xf32>
  }

  // Test 5: non-constant starts (block argument) also falls back to the
  // native op — the decompose pattern needs to read the values.
  func.func @test_slice_native_dynamic_starts(
      %input: tensor<8xf32>, %starts: tensor<1xi64>) -> tensor<4xf32> {
    // CHECK-LABEL: func.func @test_slice_native_dynamic_starts
    %ends   = arith.constant dense<[7]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends)
        : (tensor<8xf32>, tensor<1xi64>, tensor<1xi64>) -> tensor<4xf32>

    // CHECK-NOT: onnx.Slice
    // CHECK: hip.slice({{.*}}) ins(
    return %r : tensor<4xf32>
  }

  // Test 6: SliceDecompose on a tensor with a dynamic non-sliced axis.
  // axis 0 is sliced (input dim is static = 4), axis 1 is left alone
  // (input dim is ? -> the corresponding extract_slice size is a
  // tensor.dim Value, not a constant).
  func.func @test_slice_decompose_dyn_untouched(%input: tensor<4x?xf32>) -> tensor<2x?xf32> {
    // CHECK-LABEL: func.func @test_slice_decompose_dyn_untouched
    %starts = arith.constant dense<[1]> : tensor<1xi64>
    %ends   = arith.constant dense<[3]> : tensor<1xi64>
    %axes   = arith.constant dense<[0]> : tensor<1xi64>
    %steps  = arith.constant dense<[1]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<4x?xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<2x?xf32>

    // CHECK-NOT: onnx.Slice
    // CHECK-NOT: hip.slice
    // CHECK-DAG: %[[A1:.*]] = arith.constant 1 : index
    // CHECK-DAG: %[[DIM:.*]] = tensor.dim %{{.*}}, %[[A1]] : tensor<4x?xf32>
    // The first dim's slice is [start=1, size=2, step=1]; the second
    // dim is untouched and uses the runtime dim value.
    // CHECK: tensor.extract_slice %{{.*}}[1, 0] [2, %[[DIM]]] [1, 1]
    return %r : tensor<2x?xf32>
  }

  // Test 7: constant bounds on a dynamic axis. The ONNX clamp runs on
  // tensor.dim -- min(start, dim) and min(end, dim) for non-negative bounds --
  // so the slice is a view with no hip.slice and no parameter readback. An
  // empty result would start at dim, so the offset falls back to 0 then.
  func.func @test_slice_decompose_dyn_axis(%input: tensor<?xf32>) -> tensor<?xf32> {
    // CHECK-LABEL: func.func @test_slice_decompose_dyn_axis
    %starts = arith.constant dense<[1]> : tensor<1xi64>
    %ends   = arith.constant dense<[3]> : tensor<1xi64>
    %axes   = arith.constant dense<[0]> : tensor<1xi64>
    %steps  = arith.constant dense<[1]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<?xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<?xf32>

    // CHECK-NOT: hip.slice
    // CHECK: %[[DIM:.*]] = tensor.dim %{{.*}}, %{{.*}} : tensor<?xf32>
    // CHECK: %[[LO:.*]] = arith.minsi %{{.*}}, %[[DIM]] : index
    // CHECK: %[[HI:.*]] = arith.minsi %{{.*}}, %[[DIM]] : index
    // CHECK: %[[SPAN:.*]] = arith.subi %[[HI]], %[[LO]] : index
    // CHECK: %[[LEN:.*]] = arith.maxsi %[[SPAN]], %{{.*}} : index
    // CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[LEN]], %{{.*}} : index
    // CHECK: %[[OFF:.*]] = arith.select %[[EMPTY]], %{{.*}}, %[[LO]] : index
    // CHECK: tensor.extract_slice %{{.*}}[%[[OFF]]] [%[[LEN]]] [1] : tensor<?xf32> to tensor<?xf32>
    // CHECK-NOT: hip.slice
    return %r : tensor<?xf32>
  }

  // Test 7b: the shift idiom of a convolution over rows, Slice(x, 0, 1) and
  // Slice(x, 0, -1) on a dynamic row axis. A negative end is dim + end
  // clamped at 0, and a result the importer typed static keeps that extent.
  func.func @test_slice_decompose_dyn_axis_shift(%input: tensor<?x16xf16>)
      -> (tensor<1x16xf16>, tensor<?x16xf16>) {
    // CHECK-LABEL: func.func @test_slice_decompose_dyn_axis_shift
    %zero = arith.constant dense<[0]> : tensor<1xi64>
    %one  = arith.constant dense<[1]> : tensor<1xi64>
    %neg1 = arith.constant dense<[-1]> : tensor<1xi64>
    %head = "onnx.Slice"(%input, %zero, %one, %zero)
        : (tensor<?x16xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<1x16xf16>
    %body = "onnx.Slice"(%input, %zero, %neg1, %zero)
        : (tensor<?x16xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<?x16xf16>

    // CHECK-NOT: hip.slice
    // CHECK: tensor.extract_slice %{{.*}}[%{{.*}}, 0] [1, 16] [1, 1] : tensor<?x16xf16> to tensor<1x16xf16>
    // CHECK: %[[DIM:.*]] = tensor.dim %{{.*}}, %{{.*}} : tensor<?x16xf16>
    // CHECK: %[[SHIFT:.*]] = arith.addi %[[DIM]], %{{.*}} : index
    // CHECK: %[[HI:.*]] = arith.maxsi %[[SHIFT]], %{{.*}} : index
    // CHECK: tensor.extract_slice %{{.*}}[%{{.*}}, 0] [%{{.*}}, 16] [1, 1] : tensor<?x16xf16> to tensor<?x16xf16>
    // CHECK-NOT: hip.slice
    return %head, %body : tensor<1x16xf16>, tensor<?x16xf16>
  }

  // Test 7c: a negative step on a dynamic axis needs a reversed view of
  // run-time length, and a constant slice of a dynamic axis that is empty for
  // every dim (equal bounds, or same-sign bounds with start >= end) may seed a
  // loop accumulator; all three stay on hip.slice.
  func.func @test_slice_native_dyn_axis(%input: tensor<?xf32>)
      -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>) {
    // CHECK-LABEL: func.func @test_slice_native_dyn_axis
    %neg1  = arith.constant dense<[-1]> : tensor<1xi64>
    %ninf  = arith.constant dense<[-9223372036854775807]> : tensor<1xi64>
    %axes  = arith.constant dense<[0]> : tensor<1xi64>
    %two   = arith.constant dense<[2]> : tensor<1xi64>
    %five  = arith.constant dense<[5]> : tensor<1xi64>
    %flip = "onnx.Slice"(%input, %neg1, %ninf, %axes, %neg1)
        : (tensor<?xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<?xf32>
    %seed = "onnx.Slice"(%input, %two, %two, %axes)
        : (tensor<?xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<?xf32>
    %backwards = "onnx.Slice"(%input, %five, %two, %axes)
        : (tensor<?xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<?xf32>

    // CHECK-NOT: tensor.extract_slice
    // CHECK: hip.slice
    // CHECK: hip.slice
    // CHECK: hip.slice
    return %flip, %seed, %backwards : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>
  }

  // Test 7d: a step of 2 on a dynamic axis divides the clamped span, rounding
  // up, and keeps the step as a static stride.
  func.func @test_slice_decompose_dyn_axis_step(%input: tensor<?xf32>) -> tensor<?xf32> {
    // CHECK-LABEL: func.func @test_slice_decompose_dyn_axis_step
    %starts = arith.constant dense<[1]> : tensor<1xi64>
    %ends   = arith.constant dense<[9]> : tensor<1xi64>
    %axes   = arith.constant dense<[0]> : tensor<1xi64>
    %steps  = arith.constant dense<[2]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<?xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<?xf32>

    // CHECK-NOT: hip.slice
    // CHECK: %[[SPAN:.*]] = arith.maxsi %{{.*}}, %{{.*}} : index
    // CHECK: %[[LEN:.*]] = arith.ceildivsi %[[SPAN]], %{{.*}} : index
    // CHECK: tensor.extract_slice %{{.*}}[%{{.*}}] [%[[LEN]]] [2] : tensor<?xf32> to tensor<?xf32>
    return %r : tensor<?xf32>
  }

  // Test 7e: the take-one-element idiom with a huge step. The result holds
  // at most one element, so the stride is 1 rather than the step, which
  // would overflow the bufferized view's strides.
  func.func @test_slice_decompose_dyn_axis_huge_step(%input: tensor<?x4xf32>) -> tensor<1x4xf32> {
    // CHECK-LABEL: func.func @test_slice_decompose_dyn_axis_huge_step
    %starts = arith.constant dense<[0]> : tensor<1xi64>
    %ends   = arith.constant dense<[9223372036854775807]> : tensor<1xi64>
    %axes   = arith.constant dense<[0]> : tensor<1xi64>
    %steps  = arith.constant dense<[9223372036854775807]> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<?x4xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>, tensor<1xi64>) -> tensor<1x4xf32>

    // CHECK-NOT: hip.slice
    // CHECK: tensor.extract_slice %{{.*}}[%{{.*}}, 0] [1, 4] [1, 1] : tensor<?x4xf32> to tensor<1x4xf32>
    return %r : tensor<1x4xf32>
  }

  // Test 8: the decode-mask idiom from Gemma-4 26B-A4B. `starts` is
  // Shape(attn)[1] - Shape(ids)[1] and `ends` is Shape(attn)[1], so the slice
  // keeps the current query positions only -- one row during decode. Both
  // bounds are host arithmetic over onnx.Shape, so the slice is a view with
  // the exact extent and no hip.slice runs: neither a device readback nor the
  // data dim, which inflated the causal mask to [1, S, S] and cost 60% of a
  // decode step.
  func.func @test_slice_native_shape_sub_extent(
      %data: tensor<?x?xi64>, %ids: tensor<?x?xi64>, %attn: tensor<?x?xi64>)
      -> tensor<?x?xi64> {
    // CHECK-LABEL: func.func @test_slice_native_shape_sub_extent
    %axes = arith.constant dense<[1]> : tensor<1xi64>
    %ids_len  = "onnx.Shape"(%ids)  {start = 1 : si64, end = 2 : si64}
        : (tensor<?x?xi64>) -> tensor<1xi64>
    %attn_len = "onnx.Shape"(%attn) {start = 1 : si64, end = 2 : si64}
        : (tensor<?x?xi64>) -> tensor<1xi64>
    %starts = "onnx.Sub"(%attn_len, %ids_len)
        : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
    %r = "onnx.Slice"(%data, %starts, %attn_len, %axes)
        : (tensor<?x?xi64>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xi64>

    // SliceToHip fires before the operands are rewritten, so `starts` resolves
    // through the ONNX spelling (onnx.Sub of two onnx.Shape) and the walker
    // emits the tensor.dim / arith.subi below itself. That is also the order
    // Gemma-4 takes in the real pipeline, so this is the production path; test
    // 10 covers the post-conversion spelling, which the same walk accepts
    // because the greedy driver does not guarantee either order.
    // CHECK-NOT: hip.slice
    // CHECK: %[[D0:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?x?xi64>
    // CHECK: %[[D1:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?x?xi64>
    // CHECK: arith.subi %{{.*}}, %{{.*}} : index
    // CHECK: %[[LO:.*]] = arith.minsi %{{.*}}, %[[D1]] : index
    // CHECK: %[[HI:.*]] = arith.minsi %{{.*}}, %[[D1]] : index
    // CHECK: %[[LEN:.*]] = arith.subi %[[HI]], %[[LO]] : index
    // CHECK: %[[EXT:.*]] = arith.maxsi %[[LEN]], %{{.*}} : index
    // CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[EXT]], %{{.*}} : index
    // CHECK: %[[OFF:.*]] = arith.select %[[EMPTY]], %{{.*}}, %{{.*}} : index
    // CHECK: tensor.extract_slice %arg1[0, %[[OFF]]] [%[[D0]], %[[EXT]]] [1, 1]
    // CHECK-NOT: hip.slice
    return %r : tensor<?x?xi64>
  }

  // Test 9: an opaque `starts` (a graph input, not shape arithmetic) is not
  // host-resolvable, so both bounds are read back from the device rather than
  // falling back to the data dim, which would be the wrong extent.
  func.func @test_slice_native_opaque_starts(
      %data: tensor<?xi64>, %starts: tensor<1xi64>, %ends: tensor<1xi64>)
      -> tensor<?xi64> {
    // CHECK-LABEL: func.func @test_slice_native_opaque_starts
    %axes = arith.constant dense<[0]> : tensor<1xi64>
    %r = "onnx.Slice"(%data, %starts, %ends, %axes)
        : (tensor<?xi64>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?xi64>

    // CHECK: %[[DIM:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?xi64>
    // CHECK: hip.readback_scalar(%arg0, %{{.*}} : tensor<i64>) -> i64
    // CHECK: hip.readback_scalar(%arg0, %{{.*}} : tensor<i64>) -> i64
    // CHECK-NOT: hip.readback_scalar
    // CHECK: %[[SPAN:.*]] = arith.subi %{{.*}}, %{{.*}} : index
    // CHECK: %[[EXT:.*]] = arith.maxsi %[[SPAN]], %{{.*}} : index
    // CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[EXT]], %{{.*}} : index
    // CHECK: %[[CAP:.*]] = arith.select %[[EMPTY]], %[[DIM]], %[[EXT]] : index
    // CHECK: tensor.empty(%[[CAP]]) : tensor<?xi64>
    // CHECK: hip.slice
    return %r : tensor<?xi64>
  }

  // Test 10: the same idiom already rewritten into the post-conversion
  // spelling, which is the other order the greedy driver may produce and which
  // test 8 therefore does not reach. Feeding it pre-lowered pins that branch of
  // the walk: `from_elements(index_cast(tensor.dim))` for the shapes and
  // hip.sub for the arithmetic, with the index_cast unwrapped rather than cast
  // a second time. Without a test here, an ordering change elsewhere would
  // silently drop back to the data-dim upper bound and nothing would fail.
  func.func @test_slice_native_lowered_shape_sub_extent(
      %ctx: !hip.context, %data: tensor<?x?xi64>, %ids: tensor<?x?xi64>,
      %attn: tensor<?x?xi64>) -> tensor<?x?xi64> {
    // CHECK-LABEL: func.func @test_slice_native_lowered_shape_sub_extent
    %c1 = arith.constant 1 : index
    %axes = arith.constant dense<[1]> : tensor<1xi64>

    %ids_dim = tensor.dim %ids, %c1 : tensor<?x?xi64>
    %ids_i64 = arith.index_cast %ids_dim : index to i64
    %ids_len = tensor.from_elements %ids_i64 : tensor<1xi64>

    %attn_dim = tensor.dim %attn, %c1 : tensor<?x?xi64>
    %attn_i64 = arith.index_cast %attn_dim : index to i64
    %attn_len = tensor.from_elements %attn_i64 : tensor<1xi64>

    %sub_init = tensor.empty() : tensor<1xi64>
    %starts = hip.sub(%ctx) ins(%attn_len, %ids_len : tensor<1xi64>,
        tensor<1xi64>) outs(%sub_init : tensor<1xi64>) : tensor<1xi64>

    %r = "onnx.Slice"(%data, %starts, %attn_len, %axes)
        : (tensor<?x?xi64>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xi64>

    // The bounds resolve to the two dims the from_elements were packed from,
    // with the index_cast unwrapped, so `starts` is an index-domain subi of
    // them; the view's extent is then the clamped end minus the clamped start,
    // not the data dim.
    // CHECK-NOT: hip.slice
    // CHECK: %[[D0:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?x?xi64>
    // CHECK: %[[D1:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?x?xi64>
    // CHECK: arith.subi %{{.*}}, %{{.*}} : index
    // CHECK: %[[LO:.*]] = arith.minsi %{{.*}}, %[[D1]] : index
    // CHECK: %[[HI:.*]] = arith.minsi %{{.*}}, %[[D1]] : index
    // CHECK: %[[LEN:.*]] = arith.subi %[[HI]], %[[LO]] : index
    // CHECK: %[[EXT:.*]] = arith.maxsi %[[LEN]], %{{.*}} : index
    // CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[EXT]], %{{.*}} : index
    // CHECK: %[[OFF:.*]] = arith.select %[[EMPTY]], %{{.*}}, %{{.*}} : index
    // CHECK: tensor.extract_slice %arg1[0, %[[OFF]]] [%[[D0]], %[[EXT]]] [1, 1]
    // CHECK-NOT: hip.slice
    return %r : tensor<?x?xi64>
  }

  // Test 11: the `Slice(x, k, k, axis)` empty-tensor idiom, which Qwen3.6-VL's
  // windowed attention uses to seed a Concat accumulator that a hip.loop then
  // appends into. Its exact extent is 0, but the init IS the allocation, and
  // FixLoopAccumulatorOffset.cpp rewrites the loop's append offsets on the
  // stated assumption that this seed carries full capacity. Sizing it at 0 --
  // which is what #782 did before this guard -- gives the append copy a zero
  // destination pitch and the model dies at runtime. Both bounds being the
  // same SSA value is recognised without resolving either, so the data dim is
  // used directly and no extent arithmetic is emitted at all.
  func.func @test_slice_native_empty_accumulator_seed(
      %data: tensor<?x?xf16>, %k: tensor<1xi64>) -> tensor<?x?xf16> {
    // CHECK-LABEL: func.func @test_slice_native_empty_accumulator_seed
    %axes = arith.constant dense<[1]> : tensor<1xi64>
    %r = "onnx.Slice"(%data, %k, %k, %axes)
        : (tensor<?x?xf16>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xf16>

    // CHECK-NOT: arith.minsi
    // CHECK-NOT: arith.select
    // CHECK: %[[D0:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?x?xf16>
    // CHECK: %[[D1:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?x?xf16>
    // CHECK: tensor.empty(%[[D0]], %[[D1]]) : tensor<?x?xf16>
    // CHECK: hip.slice
    return %r : tensor<?x?xf16>
  }

  // Test 12: the opset<10 `Slice-1` form, where starts/ends/axes are
  // attributes and `data` is the only operand. Nothing upgrades opsets in this
  // pipeline, so without SliceLegacyAttrsToOperands this reaches
  // SliceDecompose with one operand and is rejected by its arity check -- which
  // is how both Topaz models (drw-v1, prap-v3, both opset 9) failed to
  // bufferize. This is drw-v1's channel extraction verbatim: take channel 3 of
  // a 4-channel NHWC image.
  func.func @test_slice_legacy_attrs_channel(%input: tensor<1x256x256x4xf32>)
      -> tensor<1x256x256x1xf32> {
    // CHECK-LABEL: func.func @test_slice_legacy_attrs_channel
    // `ends` keeps the exporter's INT32_MAX sentinel on the untouched axes;
    // SliceDecompose's per-axis clamp maps it onto the dim.
    %r = "onnx.Slice"(%input) {
        starts = [0, 0, 0, 3],
        ends = [2147483647, 2147483647, 2147483647, 4],
        axes = [0, 1, 2, 3]
      } : (tensor<1x256x256x4xf32>) -> tensor<1x256x256x1xf32>

    // CHECK-NOT: onnx.Slice
    // CHECK-NOT: hip.slice
    // CHECK: tensor.extract_slice {{.*}}[0, 0, 0, 3] [1, 256, 256, 1] [1, 1, 1, 1]

    return %r : tensor<1x256x256x1xf32>
  }

  // Test 13: legacy form naming fewer axes than the data has dims, as prap-v3
  // does -- two of four axes here, so the explicit short `axes` list is what
  // is actually under test. The rewrite must pass it through as written: if it
  // instead expanded `axes` to the data rank, starts/ends/axes would mismatch,
  // SliceDecompose would fall through, and the CHECK-NOTs below would fire.
  // The untouched trailing axes must survive at full extent.
  func.func @test_slice_legacy_attrs_partial_axes(%input: tensor<8x6x4x2xf32>)
      -> tensor<8x5x4x2xf32> {
    // CHECK-LABEL: func.func @test_slice_legacy_attrs_partial_axes
    %r = "onnx.Slice"(%input) {
        starts = [0, 1],
        ends = [2147483647, 2147483647],
        axes = [0, 1]
      } : (tensor<8x6x4x2xf32>) -> tensor<8x5x4x2xf32>

    // CHECK-NOT: onnx.Slice
    // CHECK-NOT: hip.slice
    // CHECK: tensor.extract_slice {{.*}}[0, 1, 0, 0] [8, 5, 4, 2] [1, 1, 1, 1]

    return %r : tensor<8x5x4x2xf32>
  }

  // Test 14: legacy form with `axes` omitted entirely, which ONNX defines as
  // the leading dims.
  func.func @test_slice_legacy_attrs_default_axes(%input: tensor<4x6xf32>)
      -> tensor<2x6xf32> {
    // CHECK-LABEL: func.func @test_slice_legacy_attrs_default_axes
    %r = "onnx.Slice"(%input) {
        starts = [1],
        ends = [3]
      } : (tensor<4x6xf32>) -> tensor<2x6xf32>

    // CHECK-NOT: onnx.Slice
    // CHECK: tensor.extract_slice {{.*}}[1, 0] [2, 6] [1, 1]

    return %r : tensor<2x6xf32>
  }

  // Test 15: Slice of a length-3 vector from index 3 through INT64_MAX. ONNX
  // clamps both bounds to 3 and the result is empty. extract_slice cannot use
  // offset 3 on a dim of 3, so the view is taken at offset 0 with size 0.
  func.func @test_slice_decompose_empty_past_end(%input: tensor<3xi64>)
      -> tensor<0xi64> {
    // CHECK-LABEL: func.func @test_slice_decompose_empty_past_end
    %starts = arith.constant dense<3> : tensor<1xi64>
    %ends = arith.constant dense<9223372036854775807> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends)
        : (tensor<3xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<0xi64>

    // CHECK-NOT: onnx.Slice
    // CHECK-NOT: hip.slice
    // CHECK: tensor.extract_slice {{.*}}[0] [0] [1] : tensor<3xi64> to tensor<0xi64>

    return %r : tensor<0xi64>
  }

  // Test 16: slicing an already-empty axis. offset 0 is still out of range
  // on a dim of 0, so the result is tensor.empty.
  func.func @test_slice_decompose_empty_source(%input: tensor<0xi64>)
      -> tensor<0xi64> {
    // CHECK-LABEL: func.func @test_slice_decompose_empty_source
    %starts = arith.constant dense<0> : tensor<1xi64>
    %ends = arith.constant dense<0> : tensor<1xi64>
    %r = "onnx.Slice"(%input, %starts, %ends)
        : (tensor<0xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<0xi64>

    // CHECK-NOT: onnx.Slice
    // CHECK-NOT: tensor.extract_slice
    // CHECK: tensor.empty() : tensor<0xi64>

    return %r : tensor<0xi64>
  }

  // Test 17: keep the last Shape(ids)[1] positions of the mask,
  // Slice(attn, -Shape(ids)[1], INT64_MAX). At decode that is 1 of
  // Shape(attn)[1] columns. Flash-Next's EngramGate runs it once per decode
  // step; both bounds are host arithmetic, so it is a view, not a hip.slice
  // whose runtime would copy the bounds back and synchronize the stream.
  func.func @test_slice_native_neg_shape_start(
      %attn: tensor<?x?xi64>, %ids: tensor<?x?xi64>) -> tensor<?x?xi64> {
    // CHECK-LABEL: func.func @test_slice_native_neg_shape_start
    %axes = arith.constant dense<[1]> : tensor<1xi64>
    %ends = arith.constant dense<9223372036854775807> : tensor<1xi64>
    %ids_len = "onnx.Shape"(%ids) {start = 1 : si64, end = 2 : si64}
        : (tensor<?x?xi64>) -> tensor<1xi64>
    %starts = "onnx.Neg"(%ids_len) : (tensor<1xi64>) -> tensor<1xi64>
    %r = "onnx.Slice"(%attn, %starts, %ends, %axes)
        : (tensor<?x?xi64>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xi64>

    // CHECK-NOT: hip.slice
    // CHECK: %[[D0:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?x?xi64>
    // CHECK: %[[D1:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?x?xi64>
    // CHECK: %[[IDS:.*]] = tensor.dim %arg2, %{{.*}} : tensor<?x?xi64>
    // CHECK: %[[NEG:.*]] = arith.subi %{{.*}}, %[[IDS]] : index
    // CHECK: arith.addi %[[NEG]], %[[D1]] : index
    // CHECK: %[[LO:.*]] = arith.minsi %{{.*}}, %[[D1]] : index
    // CHECK: %[[HI:.*]] = arith.minsi %{{.*}}, %[[D1]] : index
    // CHECK: %[[LEN:.*]] = arith.subi %[[HI]], %[[LO]] : index
    // CHECK: %[[EXT:.*]] = arith.maxsi %[[LEN]], %{{.*}} : index
    // CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[EXT]], %{{.*}} : index
    // CHECK: %[[OFF:.*]] = arith.select %[[EMPTY]], %{{.*}}, %{{.*}} : index
    // CHECK: tensor.extract_slice %arg1[0, %[[OFF]]] [%[[D0]], %[[EXT]]] [1, 1]
    // CHECK-NOT: hip.slice
    return %r : tensor<?x?xi64>
  }

  // Test 18: test 17 in the post-conversion spelling (hip.neg over a
  // from_elements of the packed dim).
  func.func @test_slice_native_lowered_neg_shape_start(
      %ctx: !hip.context, %attn: tensor<?x?xi64>, %ids: tensor<?x?xi64>)
      -> tensor<?x?xi64> {
    // CHECK-LABEL: func.func @test_slice_native_lowered_neg_shape_start
    %c1 = arith.constant 1 : index
    %axes = arith.constant dense<[1]> : tensor<1xi64>
    %ends = arith.constant dense<9223372036854775807> : tensor<1xi64>
    %ids_dim = tensor.dim %ids, %c1 : tensor<?x?xi64>
    %ids_i64 = arith.index_cast %ids_dim : index to i64
    %ids_len = tensor.from_elements %ids_i64 : tensor<1xi64>
    %neg_init = tensor.empty() : tensor<1xi64>
    %starts = hip.neg(%ctx) ins(%ids_len : tensor<1xi64>)
        outs(%neg_init : tensor<1xi64>) : tensor<1xi64>
    %r = "onnx.Slice"(%attn, %starts, %ends, %axes)
        : (tensor<?x?xi64>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xi64>

    // CHECK-NOT: hip.slice
    // CHECK: %[[IDS:.*]] = tensor.dim %arg2, %{{.*}} : tensor<?x?xi64>
    // CHECK: %[[D0:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?x?xi64>
    // CHECK: %[[D1:.*]] = tensor.dim %arg1, %{{.*}} : tensor<?x?xi64>
    // CHECK: %[[NEG:.*]] = arith.subi %{{.*}}, %[[IDS]] : index
    // CHECK: arith.addi %[[NEG]], %[[D1]] : index
    // CHECK: %[[LO:.*]] = arith.minsi %{{.*}}, %[[D1]] : index
    // CHECK: %[[HI:.*]] = arith.minsi %{{.*}}, %[[D1]] : index
    // CHECK: %[[LEN:.*]] = arith.subi %[[HI]], %[[LO]] : index
    // CHECK: %[[EXT:.*]] = arith.maxsi %[[LEN]], %{{.*}} : index
    // CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[EXT]], %{{.*}} : index
    // CHECK: %[[OFF:.*]] = arith.select %[[EMPTY]], %{{.*}}, %{{.*}} : index
    // CHECK: tensor.extract_slice %arg1[0, %[[OFF]]] [%[[D0]], %[[EXT]]] [1, 1]
    // CHECK-NOT: hip.slice
    return %r : tensor<?x?xi64>
  }

  // Test 19: graph-input INT32 indices stay INT32 on hip.slice. A cast to
  // i64 would skip the sign-extending runtime copy. Negative steps keep
  // this off the extract_slice fold.
  func.func @test_slice_i32_indices(%input: tensor<4x6xf32>,
                                    %starts: tensor<2xi32>,
                                    %ends: tensor<2xi32>,
                                    %axes: tensor<2xi32>,
                                    %steps: tensor<2xi32>) -> tensor<4x6xf32> {
    // CHECK-LABEL: func.func @test_slice_i32_indices
    %r = "onnx.Slice"(%input, %starts, %ends, %axes, %steps)
        : (tensor<4x6xf32>, tensor<2xi32>, tensor<2xi32>,
           tensor<2xi32>, tensor<2xi32>) -> tensor<4x6xf32>

    // CHECK-NOT: tensor.extract_slice
    // CHECK: hip.slice({{.*}}) ins({{.*}} : tensor<4x6xf32>, tensor<2xi32>, tensor<2xi32>) axes({{[^:]*}} : tensor<2xi32>) steps({{[^:]*}} : tensor<2xi32>)
    return %r : tensor<4x6xf32>
  }

  // Test 20: a dynamic Slice end of Shape(data)[last] / 2. The divisor is
  // the non-zero constant 2, so integer Div resolves and the Slice is a view
  // of half the source width. A zero or non-constant divisor
  // stays unresolved and the Slice keeps the source extent.
  func.func @test_slice_native_shape_div_extent(%input: tensor<?x2560xf32>)
      -> tensor<?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_native_shape_div_extent
    %zero = arith.constant dense<[0]> : tensor<1xi64>
    %axis = arith.constant dense<[1]> : tensor<1xi64>
    %two = arith.constant dense<[2]> : tensor<1xi64>
    %shape = "onnx.Shape"(%input) {start = 1 : si64, end = 2 : si64}
        : (tensor<?x2560xf32>) -> tensor<1xi64>
    %half = "onnx.Div"(%shape, %two) : (tensor<1xi64>, tensor<1xi64>)
        -> tensor<1xi64>
    %r = "onnx.Slice"(%input, %zero, %half, %axis)
        : (tensor<?x2560xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xf32>

    // CHECK-NOT: hip.slice
    // CHECK: arith.divsi %{{.*}}, %{{.*}} : index
    // CHECK: tensor.extract_slice %arg1[0, %{{.*}}] [%{{.*}}, %{{.*}}] [1, 1]
    // CHECK-NOT: hip.slice
    return %r : tensor<?x?xf32>
  }

  // Test 21: the same bound divided by a runtime value. The divisor is not a
  // compile-time constant, so the division does not resolve.
  func.func @test_slice_div_nonconstant_extent(%input: tensor<?x2560xf32>,
                                               %divisor: tensor<1xi64>)
      -> tensor<?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_div_nonconstant_extent
    // CHECK-NOT: arith.divsi
    // CHECK: hip.slice
    %zero = arith.constant dense<[0]> : tensor<1xi64>
    %axis = arith.constant dense<[1]> : tensor<1xi64>
    %shape = "onnx.Shape"(%input) {start = 1 : si64, end = 2 : si64}
        : (tensor<?x2560xf32>) -> tensor<1xi64>
    %half = "onnx.Div"(%shape, %divisor) : (tensor<1xi64>, tensor<1xi64>)
        -> tensor<1xi64>
    %r = "onnx.Slice"(%input, %zero, %half, %axis)
        : (tensor<?x2560xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xf32>
    return %r : tensor<?x?xf32>
  }

  // Test 22: division by the constant 0 does not resolve. A host divsi would
  // fault, so the Slice keeps the source extent.
  func.func @test_slice_div_zero_extent(%input: tensor<?x2560xf32>)
      -> tensor<?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_div_zero_extent
    // CHECK-NOT: arith.divsi
    // CHECK: hip.slice
    %zero = arith.constant dense<[0]> : tensor<1xi64>
    %axis = arith.constant dense<[1]> : tensor<1xi64>
    %shape = "onnx.Shape"(%input) {start = 1 : si64, end = 2 : si64}
        : (tensor<?x2560xf32>) -> tensor<1xi64>
    %half = "onnx.Div"(%shape, %zero) : (tensor<1xi64>, tensor<1xi64>)
        -> tensor<1xi64>
    %r = "onnx.Slice"(%input, %zero, %half, %axis)
        : (tensor<?x2560xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xf32>
    return %r : tensor<?x?xf32>
  }

  // Test 23: a TF `tf.slice(begin, size)` export left the result unranked.
  // The ends are runtime values and there is no axes operand, so the leading
  // three axes -- all of them -- are sliced. Slice keeps the data rank, so the
  // result is lowered as
  // tensor<?x?x?xf32> and the Reshape that consumes it converts too. The
  // inferred extents are the only shape consumers see, so each runtime end is
  // read back for the exact length rather than using the data dim.
  func.func @test_slice_unranked_result(%input: tensor<?x1x4xf32>,
                                        %ends: tensor<3xi32>)
      -> tensor<?x1x4xf32> {
    // CHECK-LABEL: func.func @test_slice_unranked_result
    // CHECK-NOT: onnx.Slice
    // CHECK-COUNT-3: hip.readback_scalar
    // CHECK: tensor.empty(%{{.*}}, %{{.*}}, %{{.*}}) : tensor<?x?x?xf32>
    // CHECK: %[[S:.*]] = hip.slice{{.*}} : tensor<?x?x?xf32>
    // CHECK: tensor.extract_slice %[[S]][0, 0, 0] [%{{.*}}, %{{.*}}, %{{.*}}] [1, 1, 1] : tensor<?x?x?xf32> to tensor<?x?x?xf32>
    // CHECK-NOT: onnx.Reshape
    %begin = arith.constant dense<0> : tensor<3xi32>
    %shape = arith.constant dense<[-1, 1, 4]> : tensor<3xi64>
    %s = "onnx.Slice"(%input, %begin, %ends)
        : (tensor<?x1x4xf32>, tensor<3xi32>, tensor<3xi32>) -> tensor<*xf32>
    %r = "onnx.Reshape"(%s, %shape)
        : (tensor<*xf32>, tensor<3xi64>) -> tensor<?x1x4xf32>
    return %r : tensor<?x1x4xf32>
  }

  // Test 24: an unranked result with constant bounds. The result takes the
  // static sizes extract_slice is given; a `?` on the sliced axis would fail
  // extract_slice verification.
  func.func @test_slice_unranked_const_bounds(%input: tensor<4x6xf32>)
      -> tensor<12xf32> {
    // CHECK-LABEL: func.func @test_slice_unranked_const_bounds
    // CHECK-NOT: onnx.Slice
    // CHECK-NOT: hip.readback_scalar
    // CHECK: tensor.extract_slice %{{.*}}[1, 0] [2, 6] [1, 1] : tensor<4x6xf32> to tensor<2x6xf32>
    // CHECK-NOT: onnx.Reshape
    %starts = arith.constant dense<[1]> : tensor<1xi64>
    %ends = arith.constant dense<[3]> : tensor<1xi64>
    %axes = arith.constant dense<[0]> : tensor<1xi64>
    %shape = arith.constant dense<[12]> : tensor<1xi64>
    %s = "onnx.Slice"(%input, %starts, %ends, %axes)
        : (tensor<4x6xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<*xf32>
    %r = "onnx.Reshape"(%s, %shape)
        : (tensor<*xf32>, tensor<1xi64>) -> tensor<12xf32>
    return %r : tensor<12xf32>
  }

  // Test 25: an unranked result with no axes operand and one bound for a
  // rank-2 input. Omitted axes are the leading len(starts) axes, so only axis
  // 0 is sliced: one end is read back, and axis 1 keeps its data dim. The
  // init is sized by capacity, so a zero length still allocates the data dim,
  // and an extract_slice of the exact length is the result.
  func.func @test_slice_unranked_default_axes(%input: tensor<?x4xf32>,
                                              %ends: tensor<1xi64>)
      -> tensor<?x4xf32> {
    // CHECK-LABEL: func.func @test_slice_unranked_default_axes
    // CHECK-NOT: onnx.Slice
    // CHECK: %[[DIM:.*]] = tensor.dim %{{.*}}, %{{.*}} : tensor<?x4xf32>
    // CHECK-COUNT-1: hip.readback_scalar
    // CHECK-NOT: hip.readback_scalar
    // CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[LEN:.*]], %{{.*}} : index
    // CHECK: %[[CAP:.*]] = arith.select %[[EMPTY]], %[[DIM]], %[[LEN]] : index
    // CHECK: tensor.empty(%[[CAP]]) : tensor<?x4xf32>
    // CHECK: %[[S:.*]] = hip.slice{{.*}} : tensor<?x4xf32>
    // CHECK: tensor.extract_slice %[[S]][0, 0] [%[[LEN]], 4] [1, 1] : tensor<?x4xf32> to tensor<?x4xf32>
    %starts = arith.constant dense<[0]> : tensor<1xi64>
    %s = "onnx.Slice"(%input, %starts, %ends)
        : (tensor<?x4xf32>, tensor<1xi64>, tensor<1xi64>) -> tensor<*xf32>
    %r = "onnx.Identity"(%s) : (tensor<*xf32>) -> tensor<?x4xf32>
    return %r : tensor<?x4xf32>
  }

  // Test 26: an unranked `Slice(x, k, k, axis)`. One SSA value for both bounds
  // makes the sliced axis empty at compile time, so the result is a bare
  // tensor.empty with a zero extent there and the data dim elsewhere: no
  // hip.slice, no readback. An unranked result is never a loop seed, because
  // hip.loop requires a ranked v_init.
  func.func @test_slice_unranked_empty(%input: tensor<?x?xf32>,
                                       %k: tensor<1xi64>) -> tensor<?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_unranked_empty
    // CHECK-NOT: hip.readback_scalar
    // CHECK-NOT: hip.slice
    // CHECK: %[[Z:.*]] = arith.constant 0 : index
    // CHECK: %[[D0:.*]] = tensor.dim %{{.*}}, %[[Z]] : tensor<?x?xf32>
    // CHECK: tensor.empty(%[[D0]], %[[Z]]) : tensor<?x?xf32>
    // CHECK-NOT: hip.slice
    %axes = arith.constant dense<[1]> : tensor<1xi64>
    %s = "onnx.Slice"(%input, %k, %k, %axes)
        : (tensor<?x?xf32>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<*xf32>
    %r = "onnx.Identity"(%s) : (tensor<*xf32>) -> tensor<?x?xf32>
    return %r : tensor<?x?xf32>
  }

  // Test 27: Whisper decoder_with_past's position-embedding slice,
  // `embed_positions[past_len : past_len + len]`, with both bounds built as
  // Unsqueeze of scalar `Gather(Shape(x), k)` arithmetic. The extent must come
  // from the bounds: falling back to the 448-row table sized the embedding add
  // at [B, 448, 512] and every decoder buffer after it, and the run faulted on
  // the GPU.
  func.func @test_slice_native_unsqueezed_gather_shape_extent(
      %table: tensor<448x512xf32>, %past: tensor<?x8x?x64xf32>,
      %ids: tensor<?x?xi64>) -> tensor<?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_native_unsqueezed_gather_shape_extent
    %zero = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
    %one = "onnx.Constant"() {value = dense<1> : tensor<1xi64>} : () -> tensor<1xi64>
    %k1 = "onnx.Constant"() {value = dense<1> : tensor<i64>} : () -> tensor<i64>
    %k2 = "onnx.Constant"() {value = dense<2> : tensor<i64>} : () -> tensor<i64>
    %past_shape = "onnx.Shape"(%past) : (tensor<?x8x?x64xf32>) -> tensor<4xi64>
    %past_len = "onnx.Gather"(%past_shape, %k2) {axis = 0 : si64}
        : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
    %starts = "onnx.Unsqueeze"(%past_len, %zero)
        : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
    %ids_shape = "onnx.Shape"(%ids) : (tensor<?x?xi64>) -> tensor<2xi64>
    %len = "onnx.Gather"(%ids_shape, %k1) {axis = 0 : si64}
        : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
    %end = "onnx.Add"(%past_len, %len)
        : (tensor<i64>, tensor<i64>) -> tensor<i64>
    %ends = "onnx.Unsqueeze"(%end, %zero)
        : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
    %r = "onnx.Slice"(%table, %starts, %ends, %zero, %one)
        : (tensor<448x512xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xf32>

    // CHECK: %[[PAST:.*]] = tensor.dim %arg2, %c2 : tensor<?x8x?x64xf32>
    // CHECK: %[[LEN:.*]] = tensor.dim %arg3, %c1 : tensor<?x?xi64>
    // CHECK: arith.addi %[[PAST]], %[[LEN]] : index
    // CHECK: %[[LO:.*]] = arith.minsi %{{.*}}, %{{.*}} : index
    // CHECK: %[[HI:.*]] = arith.minsi %{{.*}}, %{{.*}} : index
    // CHECK: %[[SPAN:.*]] = arith.subi %[[HI]], %[[LO]] : index
    // CHECK: %[[EXT:.*]] = arith.maxsi %[[SPAN]], %{{.*}} : index
    // CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[EXT]], %{{.*}} : index
    // CHECK: %[[CAP:.*]] = arith.select %[[EMPTY]], %{{.*}}, %[[EXT]] : index
    // CHECK: tensor.empty(%[[CAP]], %{{.*}}) : tensor<?x?xf32>
    // CHECK: hip.slice
    return %r : tensor<?x?xf32>
  }

  // Test 28: test 27 in the post-conversion spelling: Unsqueeze already
  // lowered to tensor.expand_shape, Gather(Shape) to from_elements, and the
  // Add to a rank-0 hip.add.
  func.func @test_slice_native_lowered_expand_shape_extent(
      %ctx: !hip.context, %table: tensor<448x512xf32>,
      %past: tensor<?x8x?x64xf32>, %ids: tensor<?x?xi64>) -> tensor<?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_native_lowered_expand_shape_extent
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %zero = arith.constant dense<0> : tensor<1xi64>
    %one = arith.constant dense<1> : tensor<1xi64>
    %past_dim = tensor.dim %past, %c2 : tensor<?x8x?x64xf32>
    %past_i64 = arith.index_cast %past_dim : index to i64
    %past_len = tensor.from_elements %past_i64 : tensor<i64>
    %starts = tensor.expand_shape %past_len [] output_shape [1]
        : tensor<i64> into tensor<1xi64>
    %ids_dim = tensor.dim %ids, %c1 : tensor<?x?xi64>
    %ids_i64 = arith.index_cast %ids_dim : index to i64
    %len = tensor.from_elements %ids_i64 : tensor<i64>
    %add_init = tensor.empty() : tensor<i64>
    %end = hip.add(%ctx) ins(%past_len, %len : tensor<i64>, tensor<i64>)
        outs(%add_init : tensor<i64>) -> tensor<i64>
    %ends = tensor.expand_shape %end [] output_shape [1]
        : tensor<i64> into tensor<1xi64>
    %r = "onnx.Slice"(%table, %starts, %ends, %zero, %one)
        : (tensor<448x512xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xf32>

    // CHECK: %[[PAST:.*]] = tensor.dim %arg2, %c2 : tensor<?x8x?x64xf32>
    // CHECK: %[[LEN:.*]] = tensor.dim %arg3, %c1 : tensor<?x?xi64>
    // CHECK: arith.addi %[[PAST]], %[[LEN]] : index
    // CHECK: %[[LO:.*]] = arith.minsi %{{.*}}, %{{.*}} : index
    // CHECK: %[[HI:.*]] = arith.minsi %{{.*}}, %{{.*}} : index
    // CHECK: %[[SPAN:.*]] = arith.subi %[[HI]], %[[LO]] : index
    // CHECK: %[[EXT:.*]] = arith.maxsi %[[SPAN]], %{{.*}} : index
    // CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[EXT]], %{{.*}} : index
    // CHECK: %[[CAP:.*]] = arith.select %[[EMPTY]], %{{.*}}, %[[EXT]] : index
    // CHECK: tensor.empty(%[[CAP]], %{{.*}}) : tensor<?x?xf32>
    // CHECK: hip.slice
    return %r : tensor<?x?xf32>
  }

  // Test 29: an i32 bound `Unsqueeze(n * n + 3)` wraps at 32 bits in the
  // graph (n = 65536 gives an end of 3), so the host rebuild truncates to i32
  // and sign-extends after each arithmetic step rather than computing at
  // index width.
  func.func @test_slice_native_i32_bound_wraps(
      %ctx: !hip.context, %table: tensor<448x512xf32>,
      %ids: tensor<?x?xi64>) -> tensor<?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_native_i32_bound_wraps
    %c1 = arith.constant 1 : index
    %zero = arith.constant dense<0> : tensor<1xi32>
    %one = arith.constant dense<1> : tensor<1xi32>
    %three = arith.constant dense<3> : tensor<i32>
    %ids_dim = tensor.dim %ids, %c1 : tensor<?x?xi64>
    %ids_i32 = arith.index_cast %ids_dim : index to i32
    %n = tensor.from_elements %ids_i32 : tensor<i32>
    %mul_init = tensor.empty() : tensor<i32>
    %sq = hip.mul(%ctx) ins(%n, %n : tensor<i32>, tensor<i32>)
        outs(%mul_init : tensor<i32>) -> tensor<i32>
    %add_init = tensor.empty() : tensor<i32>
    %end = hip.add(%ctx) ins(%sq, %three : tensor<i32>, tensor<i32>)
        outs(%add_init : tensor<i32>) -> tensor<i32>
    %ends = tensor.expand_shape %end [] output_shape [1]
        : tensor<i32> into tensor<1xi32>
    %r = "onnx.Slice"(%table, %zero, %ends, %zero, %one)
        : (tensor<448x512xf32>, tensor<1xi32>, tensor<1xi32>, tensor<1xi32>,
           tensor<1xi32>) -> tensor<?x?xf32>

    // CHECK: arith.index_cast %{{.*}} : i32 to index
    // CHECK: %[[SQ:.*]] = arith.muli %{{.*}}, %{{.*}} : index
    // CHECK: %[[SQ32:.*]] = arith.index_cast %[[SQ]] : index to i32
    // CHECK: %[[SQW:.*]] = arith.index_cast %[[SQ32]] : i32 to index
    // CHECK: %[[END:.*]] = arith.addi %[[SQW]], %{{.*}} : index
    // CHECK: %[[END32:.*]] = arith.index_cast %[[END]] : index to i32
    // CHECK: arith.index_cast %[[END32]] : i32 to index
    // CHECK: hip.slice
    return %r : tensor<?x?xf32>
  }

  // Test 30: flattening Add([[a], [b]], [[10, 20]]) must not reuse flat
  // indices for the broadcast operands. In particular, end[1] is a + 20,
  // not b + 20. Use device readback when host coordinate mapping is absent.
  func.func @test_slice_native_broadcast_bound_readback(
      %input: tensor<?x?x?x?xf32>, %shape_source: tensor<?x?xf32>)
      -> tensor<?x?x?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_native_broadcast_bound_readback
    %zero = arith.constant dense<0> : tensor<4xi64>
    %axes = arith.constant dense<[0, 1, 2, 3]> : tensor<4xi64>
    %column_shape = arith.constant dense<[2, 1]> : tensor<2xi64>
    %flat_shape = arith.constant dense<[4]> : tensor<1xi64>
    %offsets = arith.constant dense<[[10, 20]]> : tensor<1x2xi64>
    %shape = "onnx.Shape"(%shape_source)
        : (tensor<?x?xf32>) -> tensor<2xi64>
    %column = "onnx.Reshape"(%shape, %column_shape)
        : (tensor<2xi64>, tensor<2xi64>) -> tensor<2x1xi64>
    %sum = "onnx.Add"(%column, %offsets)
        : (tensor<2x1xi64>, tensor<1x2xi64>) -> tensor<2x2xi64>
    %ends = "onnx.Reshape"(%sum, %flat_shape)
        : (tensor<2x2xi64>, tensor<1xi64>) -> tensor<4xi64>
    %s = "onnx.Slice"(%input, %zero, %ends, %axes)
        : (tensor<?x?x?x?xf32>, tensor<4xi64>, tensor<4xi64>,
           tensor<4xi64>) -> tensor<*xf32>
    %r = "onnx.Identity"(%s) : (tensor<*xf32>) -> tensor<?x?x?x?xf32>

    // CHECK-COUNT-4: hip.readback_scalar
    // CHECK-NOT: hip.readback_scalar
    // CHECK: hip.slice
    return %r : tensor<?x?x?x?xf32>
  }

  // Test 31: the same broadcast in its post-conversion spelling.
  func.func @test_slice_native_lowered_broadcast_bound_readback(
      %ctx: !hip.context, %input: tensor<?x?x?x?xf32>,
      %shape_source: tensor<?x?xf32>) -> tensor<?x?x?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_native_lowered_broadcast_bound_readback
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant dense<0> : tensor<4xi64>
    %axes = arith.constant dense<[0, 1, 2, 3]> : tensor<4xi64>
    %offsets = arith.constant dense<[[10, 20]]> : tensor<1x2xi64>
    %a_dim = tensor.dim %shape_source, %c0 : tensor<?x?xf32>
    %b_dim = tensor.dim %shape_source, %c1 : tensor<?x?xf32>
    %a = arith.index_cast %a_dim : index to i64
    %b = arith.index_cast %b_dim : index to i64
    %shape = tensor.from_elements %a, %b : tensor<2xi64>
    %column = tensor.expand_shape %shape [[0, 1]] output_shape [2, 1]
        : tensor<2xi64> into tensor<2x1xi64>
    %init = tensor.empty() : tensor<2x2xi64>
    %sum = hip.add(%ctx) ins(%column, %offsets : tensor<2x1xi64>, tensor<1x2xi64>)
        outs(%init : tensor<2x2xi64>) -> tensor<2x2xi64>
    %ends = tensor.collapse_shape %sum [[0, 1]]
        : tensor<2x2xi64> into tensor<4xi64>
    %s = "onnx.Slice"(%input, %zero, %ends, %axes)
        : (tensor<?x?x?x?xf32>, tensor<4xi64>, tensor<4xi64>,
           tensor<4xi64>) -> tensor<*xf32>
    %r = "onnx.Identity"(%s) : (tensor<*xf32>) -> tensor<?x?x?x?xf32>

    // CHECK-COUNT-4: hip.readback_scalar
    // CHECK-NOT: hip.readback_scalar
    // CHECK: hip.slice
    return %r : tensor<?x?x?x?xf32>
  }

  // Test 32: test 30 with a ranked result. The data dim is the wrong extent
  // for a ranked result too, so the unresolved ends are read back rather
  // than falling back to it.
  func.func @test_slice_native_ranked_broadcast_bound_readback(
      %input: tensor<?x?x?x?xf32>, %shape_source: tensor<?x?xf32>)
      -> tensor<?x?x?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_native_ranked_broadcast_bound_readback
    %zero = arith.constant dense<0> : tensor<4xi64>
    %axes = arith.constant dense<[0, 1, 2, 3]> : tensor<4xi64>
    %column_shape = arith.constant dense<[2, 1]> : tensor<2xi64>
    %flat_shape = arith.constant dense<[4]> : tensor<1xi64>
    %offsets = arith.constant dense<[[10, 20]]> : tensor<1x2xi64>
    %shape = "onnx.Shape"(%shape_source)
        : (tensor<?x?xf32>) -> tensor<2xi64>
    %column = "onnx.Reshape"(%shape, %column_shape)
        : (tensor<2xi64>, tensor<2xi64>) -> tensor<2x1xi64>
    %sum = "onnx.Add"(%column, %offsets)
        : (tensor<2x1xi64>, tensor<1x2xi64>) -> tensor<2x2xi64>
    %ends = "onnx.Reshape"(%sum, %flat_shape)
        : (tensor<2x2xi64>, tensor<1xi64>) -> tensor<4xi64>
    %r = "onnx.Slice"(%input, %zero, %ends, %axes)
        : (tensor<?x?x?x?xf32>, tensor<4xi64>, tensor<4xi64>,
           tensor<4xi64>) -> tensor<?x?x?x?xf32>

    // CHECK-COUNT-4: hip.readback_scalar
    // CHECK-NOT: hip.readback_scalar
    // CHECK: tensor.empty(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : tensor<?x?x?x?xf32>
    // CHECK: hip.slice
    return %r : tensor<?x?x?x?xf32>
  }

  // Test 33: test 28's start bound with Gather(Shape) already lowered to
  // hip.gather, as when GatherToHip runs before SliceToHip. The walker reads
  // through the hip.gather to the shape vector, so the extent is host
  // arithmetic on dim 2 of %past and nothing is read back.
  func.func @test_slice_native_lowered_hip_gather_extent(
      %ctx: !hip.context, %table: tensor<448x512xf32>,
      %past: tensor<?x8x?x64xf32>) -> tensor<?x?xf32> {
    // CHECK-LABEL: func.func @test_slice_native_lowered_hip_gather_extent
    // CHECK-NOT: hip.readback_scalar
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %zero = arith.constant dense<0> : tensor<1xi64>
    %one = arith.constant dense<1> : tensor<1xi64>
    %k2 = arith.constant dense<2> : tensor<i64>
    %d0 = tensor.dim %past, %c0 : tensor<?x8x?x64xf32>
    %d1 = tensor.dim %past, %c1 : tensor<?x8x?x64xf32>
    %d2 = tensor.dim %past, %c2 : tensor<?x8x?x64xf32>
    %d3 = tensor.dim %past, %c3 : tensor<?x8x?x64xf32>
    %e0 = arith.index_cast %d0 : index to i64
    %e1 = arith.index_cast %d1 : index to i64
    %e2 = arith.index_cast %d2 : index to i64
    %e3 = arith.index_cast %d3 : index to i64
    %shape = tensor.from_elements %e0, %e1, %e2, %e3 : tensor<4xi64>
    %gather_init = tensor.empty() : tensor<i64>
    %past_len = hip.gather(%ctx) ins(%shape, %k2 : tensor<4xi64>, tensor<i64>)
        outs(%gather_init : tensor<i64>) : tensor<i64>
    %ends = tensor.expand_shape %past_len [] output_shape [1]
        : tensor<i64> into tensor<1xi64>
    %r = "onnx.Slice"(%table, %zero, %ends, %zero, %one)
        : (tensor<448x512xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<?x?xf32>

    // CHECK: %[[PAST:.*]] = tensor.dim %arg2, %c2 : tensor<?x8x?x64xf32>
    // CHECK: hip.gather
    // CHECK: arith.cmpi slt, %[[PAST]], %c0 : index
    // CHECK-NOT: hip.readback_scalar
    // CHECK: tensor.empty(%{{.*}}, %{{.*}}) : tensor<?x?xf32>
    // CHECK: hip.slice
    return %r : tensor<?x?xf32>
  }
}
