// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// onnx-fp16-compute on a module with QuantizeLinear / DequantizeLinear (QDQ)
// ops. The int8 path stays exactly as it is: the Q and DQ ops, every op that
// reads a DQ result and every op that writes a Q input are pinned in f32. The
// fp32 anchors elsewhere run in f16, but only in a region whose estimated
// saving is well above the cost of the casts around it; a small float tail, or
// one with big activations and little arithmetic, stays f32.
//
// Cases: int8_island_exact (nothing to convert, nothing changes),
// mixed_converts_fp32_only (int8 conv untouched, two fp32 convs in f16 behind
// one cast pair), dq_fed_conv_pinned, conv_feeding_q_pinned,
// layout_after_dq_pinned, custom_spelled_qdq, tiny_float_tail_skipped,
// cast_heavy_region_skipped, region_kept_whole_across_island (a small conv
// behind a Softmax converts with the big conv before it, one float region),
// negligible_share_skipped (a conv that pays for its casts but saves under 2%
// of the function stays f32), unsupported_quant_op (QLinearConv: module
// untouched).
// ============================================================================

// RUN: hip-mlir-opt --onnx-fp16-compute %s --split-input-file | FileCheck %s

// A pure int8 conv: Q -> DQ -> Conv with a DQ weight -> Q. Nothing converts.
// CHECK-LABEL: func.func @int8_island_exact
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @int8_island_exact(%x: tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xi8> {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %w8 = "onnx.Constant"() {value = dense<1> : tensor<128x128x3x3xi8>} : () -> tensor<128x128x3x3xi8>
    %q = "onnx.QuantizeLinear"(%x, %s, %z) : (tensor<1x128x64x64xf32>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xi8>
    %dq = "onnx.DequantizeLinear"(%q, %s, %z) : (tensor<1x128x64x64xi8>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xf32>
    %dw = "onnx.DequantizeLinear"(%w8, %s, %z) : (tensor<128x128x3x3xi8>, tensor<f32>, tensor<i8>) -> tensor<128x128x3x3xf32>
    %c = "onnx.Conv"(%dq, %dw) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    %o = "onnx.QuantizeLinear"(%c, %s, %z) : (tensor<1x128x64x64xf32>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xi8>
    return %o : tensor<1x128x64x64xi8>
  }
}

// -----

// An int8 conv followed by an fp32 tail: the int8 conv, its Relu and the Q / DQ
// ops stay as they are; the two fp32 convs behind the Relu run in f16, with
// one cast down in front of the first and one cast up at the return.
// CHECK-LABEL: func.func @mixed_converts_fp32_only
// CHECK: "onnx.QuantizeLinear"
// CHECK: %[[DQ:.*]] = "onnx.DequantizeLinear"(%{{.*}}, %{{.*}}, %{{.*}}) : (tensor<1x128x64x64xi8>
// CHECK: %[[DW:.*]] = "onnx.DequantizeLinear"(%{{.*}}, %{{.*}}, %{{.*}}) : (tensor<128x128x3x3xi8>
// CHECK: %[[C0:.*]] = "onnx.Conv"(%[[DQ]], %[[DW]]) {{.*}} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
// CHECK: %[[R0:.*]] = "onnx.Relu"(%[[C0]]) : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32>
// CHECK: %[[H:.*]] = "onnx.Cast"(%[[R0]]) {to = f16} : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf16>
// CHECK: %[[C1:.*]] = "onnx.Conv"(%[[H]], %{{.*}}) {{.*}} : (tensor<1x128x64x64xf16>, tensor<128x128x3x3xf16>) -> tensor<1x128x64x64xf16>
// CHECK: %[[R1:.*]] = "onnx.Relu"(%[[C1]]) : (tensor<1x128x64x64xf16>) -> tensor<1x128x64x64xf16>
// CHECK: %[[C2:.*]] = "onnx.Conv"(%[[R1]], %{{.*}}) {{.*}} : (tensor<1x128x64x64xf16>, tensor<128x128x3x3xf16>) -> tensor<1x128x64x64xf16>
// CHECK: %[[Y:.*]] = "onnx.Cast"(%[[C2]]) {to = f32} : (tensor<1x128x64x64xf16>) -> tensor<1x128x64x64xf32>
// CHECK-NOT: onnx.Cast
// CHECK: return %[[Y]]
module {
  func.func @mixed_converts_fp32_only(%x: tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32> {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %w8 = "onnx.Constant"() {value = dense<1> : tensor<128x128x3x3xi8>} : () -> tensor<128x128x3x3xi8>
    %wf = "onnx.Constant"() {value = dense<0.5> : tensor<128x128x3x3xf32>} : () -> tensor<128x128x3x3xf32>
    %q = "onnx.QuantizeLinear"(%x, %s, %z) : (tensor<1x128x64x64xf32>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xi8>
    %dq = "onnx.DequantizeLinear"(%q, %s, %z) : (tensor<1x128x64x64xi8>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xf32>
    %dw = "onnx.DequantizeLinear"(%w8, %s, %z) : (tensor<128x128x3x3xi8>, tensor<f32>, tensor<i8>) -> tensor<128x128x3x3xf32>
    %c0 = "onnx.Conv"(%dq, %dw) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    %r0 = "onnx.Relu"(%c0) : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32>
    %c1 = "onnx.Conv"(%r0, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    %r1 = "onnx.Relu"(%c1) : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32>
    %c2 = "onnx.Conv"(%r1, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    return %c2 : tensor<1x128x64x64xf32>
  }
}

// -----

// An fp32 conv that reads a DQ result directly is an int8 neighbour: it stays
// f32 and so does everything the cast would have had to cross. The conv behind
// the Relu converts, with its own cast pair.
// CHECK-LABEL: func.func @dq_fed_conv_pinned
// CHECK: %[[DQ:.*]] = "onnx.DequantizeLinear"
// CHECK: %[[C0:.*]] = "onnx.Conv"(%[[DQ]], %{{.*}}) {{.*}} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
// CHECK: %[[R0:.*]] = "onnx.Relu"(%[[C0]]) : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32>
// CHECK: %[[H:.*]] = "onnx.Cast"(%[[R0]]) {to = f16}
// CHECK: "onnx.Conv"(%[[H]], %{{.*}}) {{.*}} : (tensor<1x128x64x64xf16>, tensor<128x128x3x3xf16>) -> tensor<1x128x64x64xf16>
// CHECK: "onnx.Conv"(%{{.*}}, %{{.*}}) {{.*}} : (tensor<1x128x64x64xf16>, tensor<128x128x3x3xf16>) -> tensor<1x128x64x64xf16>
module {
  func.func @dq_fed_conv_pinned(%x: tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32> {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %wf = "onnx.Constant"() {value = dense<0.5> : tensor<128x128x3x3xf32>} : () -> tensor<128x128x3x3xf32>
    %q = "onnx.QuantizeLinear"(%x, %s, %z) : (tensor<1x128x64x64xf32>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xi8>
    %dq = "onnx.DequantizeLinear"(%q, %s, %z) : (tensor<1x128x64x64xi8>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xf32>
    %c0 = "onnx.Conv"(%dq, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    %r0 = "onnx.Relu"(%c0) : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32>
    %c1 = "onnx.Conv"(%r0, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    %c2 = "onnx.Conv"(%c1, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    return %c2 : tensor<1x128x64x64xf32>
  }
}

// -----

// An fp32 conv whose result goes into a Quantize (through a Reshape) is an int8
// neighbour as well: it stays f32 with the Reshape, and the Q input is f32.
// CHECK-LABEL: func.func @conv_feeding_q_pinned
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @conv_feeding_q_pinned(%x: tensor<1x128x64x64xf32>) -> tensor<1x128x4096xi8> {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %shape = "onnx.Constant"() {value = dense<[1, 128, 4096]> : tensor<3xi64>} : () -> tensor<3xi64>
    %wf = "onnx.Constant"() {value = dense<0.5> : tensor<128x128x3x3xf32>} : () -> tensor<128x128x3x3xf32>
    %c = "onnx.Conv"(%x, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    %r = "onnx.Reshape"(%c, %shape) : (tensor<1x128x64x64xf32>, tensor<3xi64>) -> tensor<1x128x4096xf32>
    %q = "onnx.QuantizeLinear"(%r, %s, %z) : (tensor<1x128x4096xf32>, tensor<f32>, tensor<i8>) -> tensor<1x128x4096xi8>
    return %q : tensor<1x128x4096xi8>
  }
}

// -----

// A layout op behind a DQ is part of the int8 neighbourhood, and so is the
// anchor after it: a Transpose of a DQ result feeding a MatMul stays f32.
// CHECK-LABEL: func.func @layout_after_dq_pinned
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @layout_after_dq_pinned(%x: tensor<1x1024x1024xi8>) -> tensor<1x1024x1024xf32> {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %wf = "onnx.Constant"() {value = dense<0.5> : tensor<1024x1024xf32>} : () -> tensor<1024x1024xf32>
    %dq = "onnx.DequantizeLinear"(%x, %s, %z) : (tensor<1x1024x1024xi8>, tensor<f32>, tensor<i8>) -> tensor<1x1024x1024xf32>
    %t = "onnx.Transpose"(%dq) {perm = [0, 2, 1]} : (tensor<1x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %m = "onnx.MatMul"(%t, %wf) : (tensor<1x1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    return %m : tensor<1x1024x1024xf32>
  }
}

// -----

// The importer may spell the Q / DQ ops as onnx.Custom with a function name;
// they are int8 neighbours all the same.
// CHECK-LABEL: func.func @custom_spelled_qdq
// CHECK: %[[DQ:.*]] = "onnx.Custom"
// CHECK: "onnx.Conv"(%[[DQ]], %{{.*}}) {{.*}} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
// CHECK-NOT: f16
module {
  func.func @custom_spelled_qdq(%x: tensor<1x128x64x64xi8>) -> tensor<1x128x64x64xf32> {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %wf = "onnx.Constant"() {value = dense<0.5> : tensor<128x128x3x3xf32>} : () -> tensor<128x128x3x3xf32>
    %dq = "onnx.Custom"(%x, %s, %z) {function_name = "DequantizeLinear", domain_name = "com.microsoft"} : (tensor<1x128x64x64xi8>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xf32>
    %c = "onnx.Conv"(%dq, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    return %c : tensor<1x128x64x64xf32>
  }
}

// -----

// A small float tail behind an int8 conv: the saving of its one tiny conv is
// below the 50 us floor and well below twice its casts, so it stays f32.
// CHECK-LABEL: func.func @tiny_float_tail_skipped
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @tiny_float_tail_skipped(%x: tensor<1x16x16x16xf32>) -> tensor<1x16x16x16xf32> {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %wf = "onnx.Constant"() {value = dense<0.5> : tensor<16x16x3x3xf32>} : () -> tensor<16x16x3x3xf32>
    %q = "onnx.QuantizeLinear"(%x, %s, %z) : (tensor<1x16x16x16xf32>, tensor<f32>, tensor<i8>) -> tensor<1x16x16x16xi8>
    %dq = "onnx.DequantizeLinear"(%q, %s, %z) : (tensor<1x16x16x16xi8>, tensor<f32>, tensor<i8>) -> tensor<1x16x16x16xf32>
    %r = "onnx.Relu"(%dq) : (tensor<1x16x16x16xf32>) -> tensor<1x16x16x16xf32>
    %c = "onnx.Conv"(%r, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x16x16x16xf32>, tensor<16x16x3x3xf32>) -> tensor<1x16x16x16xf32>
    return %c : tensor<1x16x16x16xf32>
  }
}

// -----

// Big activations, little arithmetic: a 1x1 conv from 4 to 4 channels over a
// 512x512 image costs more in casts (2 x 6 MB moved) than f16 saves, so the
// region stays f32 although the conv itself is convertible.
// CHECK-LABEL: func.func @cast_heavy_region_skipped
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @cast_heavy_region_skipped(%x: tensor<1x4x512x512xf32>) -> tensor<1x4x512x512xf32> {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %wf = "onnx.Constant"() {value = dense<0.5> : tensor<4x4x1x1xf32>} : () -> tensor<4x4x1x1xf32>
    %q = "onnx.QuantizeLinear"(%x, %s, %z) : (tensor<1x4x512x512xf32>, tensor<f32>, tensor<i8>) -> tensor<1x4x512x512xi8>
    %dq = "onnx.DequantizeLinear"(%q, %s, %z) : (tensor<1x4x512x512xi8>, tensor<f32>, tensor<i8>) -> tensor<1x4x512x512xf32>
    %r = "onnx.Relu"(%dq) : (tensor<1x4x512x512xf32>) -> tensor<1x4x512x512xf32>
    %c = "onnx.Conv"(%r, %wf) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x4x512x512xf32>, tensor<4x4x1x1xf32>) -> tensor<1x4x512x512xf32>
    return %c : tensor<1x4x512x512xf32>
  }
}

// -----

// The ops between the int8 neighbours form one float region and it converts
// whole: the 1x1 conv behind the Softmax saves next to nothing alone (see
// tiny_float_tail_skipped), but it is in the region of the big 3x3 conv, so it
// runs in f16 too instead of leaving the Softmax chain half converted.
// CHECK-LABEL: func.func @region_kept_whole_across_island
// CHECK: %[[DQ:.*]] = "onnx.DequantizeLinear"
// CHECK: %[[R:.*]] = "onnx.Relu"(%[[DQ]]) : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32>
// CHECK: %[[H:.*]] = "onnx.Cast"(%[[R]]) {to = f16}
// CHECK: %[[C:.*]] = "onnx.Conv"(%[[H]], %{{.*}}) {{.*}} -> tensor<1x128x64x64xf16>
// CHECK: %[[CF:.*]] = "onnx.Cast"(%[[C]]) {to = f32}
// CHECK: %[[S:.*]] = "onnx.Softmax"(%[[CF]]) {axis = 1 : si64} : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32>
// CHECK: %[[SH:.*]] = "onnx.Cast"(%[[S]]) {to = f16}
// CHECK: %[[C2:.*]] = "onnx.Conv"(%[[SH]], %{{.*}}) {{.*}} : (tensor<1x128x64x64xf16>, tensor<4x128x1x1xf16>) -> tensor<1x4x64x64xf16>
// CHECK: "onnx.Cast"(%[[C2]]) {to = f32}
module {
  func.func @region_kept_whole_across_island(%x: tensor<1x128x64x64xf32>) -> tensor<1x4x64x64xf32> {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<128x128x3x3xf32>} : () -> tensor<128x128x3x3xf32>
    %w2 = "onnx.Constant"() {value = dense<0.5> : tensor<4x128x1x1xf32>} : () -> tensor<4x128x1x1xf32>
    %q = "onnx.QuantizeLinear"(%x, %s, %z) : (tensor<1x128x64x64xf32>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xi8>
    %dq = "onnx.DequantizeLinear"(%q, %s, %z) : (tensor<1x128x64x64xi8>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xf32>
    %r = "onnx.Relu"(%dq) : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32>
    %c = "onnx.Conv"(%r, %w) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    %sm = "onnx.Softmax"(%c) {axis = 1 : si64} : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32>
    %c2 = "onnx.Conv"(%sm, %w2) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<4x128x1x1xf32>) -> tensor<1x4x64x64xf32>
    return %c2 : tensor<1x4x64x64xf32>
  }
}

// -----

// A fp32 conv that pays for its casts (about 90 us saved, 6 us of casts) but is
// about 1% of the function, the rest being a big int8 conv: f16 would cost
// accuracy for no visible speedup, so it stays f32.
// CHECK-LABEL: func.func @negligible_share_skipped
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @negligible_share_skipped(%x: tensor<1x128x512x512xf32>, %y: tensor<1x128x64x64xf32>) -> (tensor<1x128x512x512xi8>, tensor<1x128x64x64xf32>) {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %w8 = "onnx.Constant"() {value = dense<1> : tensor<128x128x3x3xi8>} : () -> tensor<128x128x3x3xi8>
    %wf = "onnx.Constant"() {value = dense<0.5> : tensor<128x128x3x3xf32>} : () -> tensor<128x128x3x3xf32>
    %q = "onnx.QuantizeLinear"(%x, %s, %z) : (tensor<1x128x512x512xf32>, tensor<f32>, tensor<i8>) -> tensor<1x128x512x512xi8>
    %dq = "onnx.DequantizeLinear"(%q, %s, %z) : (tensor<1x128x512x512xi8>, tensor<f32>, tensor<i8>) -> tensor<1x128x512x512xf32>
    %dw = "onnx.DequantizeLinear"(%w8, %s, %z) : (tensor<128x128x3x3xi8>, tensor<f32>, tensor<i8>) -> tensor<128x128x3x3xf32>
    %c = "onnx.Conv"(%dq, %dw) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x512x512xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x512x512xf32>
    %o = "onnx.QuantizeLinear"(%c, %s, %z) : (tensor<1x128x512x512xf32>, tensor<f32>, tensor<i8>) -> tensor<1x128x512x512xi8>
    %r = "onnx.Relu"(%y) : (tensor<1x128x64x64xf32>) -> tensor<1x128x64x64xf32>
    %c2 = "onnx.Conv"(%r, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    return %o, %c2 : tensor<1x128x512x512xi8>, tensor<1x128x64x64xf32>
  }
}

// -----

// A quantization op other than plain QuantizeLinear / DequantizeLinear (here
// QLinearConv) keeps the whole module exactly as it is, big fp32 conv included.
// CHECK-LABEL: func.func @unsupported_quant_op
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @unsupported_quant_op(%x: tensor<1x128x64x64xf32>, %xq: tensor<1x128x64x64xi8>, %s: tensor<f32>, %z: tensor<i8>, %w8: tensor<128x128x1x1xi8>) -> (tensor<1x128x64x64xf32>, tensor<1x128x64x64xi8>) {
    %wf = "onnx.Constant"() {value = dense<0.5> : tensor<128x128x3x3xf32>} : () -> tensor<128x128x3x3xf32>
    %q = "onnx.QLinearConv"(%xq, %s, %z, %w8, %s, %z, %s, %z) : (tensor<1x128x64x64xi8>, tensor<f32>, tensor<i8>, tensor<128x128x1x1xi8>, tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>) -> tensor<1x128x64x64xi8>
    %c = "onnx.Conv"(%x, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    return %c, %q : tensor<1x128x64x64xf32>, tensor<1x128x64x64xi8>
  }
}

// -----

// A custom-spelled quantization op (com.microsoft QLinearAdd via onnx.Custom)
// also makes the whole mixed module off limits, big fp32 conv included.
// CHECK-LABEL: func.func @unsupported_custom_quant_op
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @unsupported_custom_quant_op(%x: tensor<1x128x64x64xf32>, %a: tensor<1x8xi8>, %b: tensor<1x8xi8>) -> (tensor<1x128x64x64xf32>, tensor<1x8xi8>) {
    %wf = "onnx.Constant"() {value = dense<0.5> : tensor<128x128x3x3xf32>} : () -> tensor<128x128x3x3xf32>
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %q = "onnx.Custom"(%a, %s, %z, %b, %s, %z, %s, %z) {
      domain_name = "com.microsoft", function_name = "QLinearAdd"
    } : (tensor<1x8xi8>, tensor<f32>, tensor<i8>, tensor<1x8xi8>, tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>) -> tensor<1x8xi8>
    %c = "onnx.Conv"(%x, %wf) {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : (tensor<1x128x64x64xf32>, tensor<128x128x3x3xf32>) -> tensor<1x128x64x64xf32>
    return %c, %q : tensor<1x128x64x64xf32>, tensor<1x8xi8>
  }
}

// -----

// A zero-row Gemm in a module containing Q/DQ must not divide by zero when
// selectRegions estimates anchor FLOPs (both non-transposed and transA = 1).
// CHECK-LABEL: func.func @zero_row_gemm_in_qdq_module
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @zero_row_gemm_in_qdq_module(%a: tensor<0x8xf32>, %at: tensor<8x0xf32>, %x: tensor<1x8xf32>) -> (tensor<0x16xf32>, tensor<0x16xf32>, tensor<1x8xi8>) {
    %s = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %b = "onnx.Constant"() {value = dense<0.5> : tensor<8x16xf32>} : () -> tensor<8x16xf32>
    %q = "onnx.QuantizeLinear"(%x, %s, %z) : (tensor<1x8xf32>, tensor<f32>, tensor<i8>) -> tensor<1x8xi8>
    %g0 = "onnx.Gemm"(%a, %b) : (tensor<0x8xf32>, tensor<8x16xf32>) -> tensor<0x16xf32>
    %g1 = "onnx.Gemm"(%at, %b) {transA = 1 : si64} : (tensor<8x0xf32>, tensor<8x16xf32>) -> tensor<0x16xf32>
    return %g0, %g1, %q : tensor<0x16xf32>, tensor<0x16xf32>, tensor<1x8xi8>
  }
}
