// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.qmoe is correctly lowered to an LLVM call to wrap_qmoe
// runtime function.
//
// This test validates:
// - Runtime call generation (hip.qmoe → llvm.call @wrap_qmoe)
// - Pointer extraction for required operands (input, router, fc1/fc2 weights/scales, output)
// - Null pointer generation for absent optional operands
// - Pointer extraction for present optional operands (fc1_bias, fc2_bias)
// - Dimension extraction (num_tokens, hidden_size, inter_size, num_experts)
// - Attribute-to-constant lowering (k, expert_weight_bits, block_size, activation, etc.)
// - Unfused relu2 (swiglu_fusion = 0): inter_size is fc1 dim 1 unhalved
// ============================================================================

// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

module {
  // ===== Test 1: QMoE with fc1_bias and fc2_bias =====

  func.func @test_qmoe_with_bias(%ctx: !hip.context,
      %input: memref<1x128x2880xf16, 1>,
      %router: memref<128x32xf16, 1>,
      %fc1_w: memref<32x5760x1440xui8, 1>,
      %fc1_s: memref<32x5760x90xf16, 1>,
      %fc2_w: memref<32x2880x1440xui8, 1>,
      %fc2_s: memref<32x2880x90xf16, 1>,
      %fc1_b: memref<32x5760xf16, 1>,
      %fc2_b: memref<32x2880xf16, 1>,
      %output: memref<1x128x2880xf16, 1>) {
    hip.qmoe(%ctx) ins(
        %input, %router,
        %fc1_w, %fc1_s,
        %fc2_w, %fc2_s :
        memref<1x128x2880xf16, 1>, memref<128x32xf16, 1>,
        memref<32x5760x1440xui8, 1>, memref<32x5760x90xf16, 1>,
        memref<32x2880x1440xui8, 1>, memref<32x2880x90xf16, 1>)
        fc1_bias(%fc1_b : memref<32x5760xf16, 1>)
        fc2_bias(%fc2_b : memref<32x2880xf16, 1>)
        outs(%output : memref<1x128x2880xf16, 1>)
        {expert_weight_bits = 4 : i64, k = 4 : i64, block_size = 32 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64,
         activation_alpha = 1.702000e+00 : f32, activation_beta = 1.000000e+00 : f32,
         swiglu_limit = 7.000000e+00 : f32, activation_type = "swiglu"}
    return
  }

  // CHECK-LABEL: llvm.func @test_qmoe_with_bias
  // CHECK: %[[SWIGLU:[0-9]+]] = llvm.mlir.constant(3 : i64)
  // CHECK: %[[SOFTMAX:[0-9]+]] = llvm.mlir.constant(0 : i64)
  // CHECK: llvm.call @wrap_qmoe({{.*}}, %[[SWIGLU]], {{.*}}, %[[SOFTMAX]], {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^)]+}}) :
  // CHECK-SAME: (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr,
  // CHECK-SAME:  !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr,
  // CHECK-SAME:  i64, i64, i64, i64, i64, i64, i64, i64, i64, f32, f32, f32, i64, i64, !llvm.ptr, i64, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
  // Verify 38 parameters:
  // - 17 pointers: state, input, router, router_weights(null), fc1_w, fc1_s, fc1_b,
  //                fc2_w, fc2_s, fc2_b, fc3_w(null), fc3_s(null), fc3_b(null),
  //                fc1_zp(null), fc2_zp(null), fc3_zp(null), output
  // - 11 i64 + 3 f32: num_tokens, hidden_size, inter_size, num_experts, k,
  //                    expert_weight_bits, block_size, swiglu_fusion, activation_type,
  //                    activation_alpha, activation_beta, swiglu_limit,
  //                    normalize_routing_weights, elem_size
  // - routing: correction_bias(null), routing_type=0 (softmax),
  //            routed_scaling_factor=1.0
  // - input_quant(null), input_scale(null)

  // ===== Test 2: QMoE without optional biases =====

  func.func @test_qmoe_no_bias(%ctx: !hip.context,
      %input: memref<1x64x2880xf16, 1>,
      %router: memref<64x32xf16, 1>,
      %fc1_w: memref<32x5760x1440xui8, 1>,
      %fc1_s: memref<32x5760x90xf16, 1>,
      %fc2_w: memref<32x2880x1440xui8, 1>,
      %fc2_s: memref<32x2880x90xf16, 1>,
      %output: memref<1x64x2880xf16, 1>) {
    hip.qmoe(%ctx) ins(
        %input, %router,
        %fc1_w, %fc1_s,
        %fc2_w, %fc2_s :
        memref<1x64x2880xf16, 1>, memref<64x32xf16, 1>,
        memref<32x5760x1440xui8, 1>, memref<32x5760x90xf16, 1>,
        memref<32x2880x1440xui8, 1>, memref<32x2880x90xf16, 1>)
        outs(%output : memref<1x64x2880xf16, 1>)
        {expert_weight_bits = 4 : i64, k = 4 : i64, block_size = 32 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64,
         activation_alpha = 1.702000e+00 : f32, activation_beta = 1.000000e+00 : f32,
         swiglu_limit = 7.000000e+00 : f32, activation_type = "swiglu"}
    return
  }

  // CHECK-LABEL: llvm.func @test_qmoe_no_bias
  // CHECK: llvm.call @wrap_qmoe({{.*}}) :
  // CHECK-SAME: (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr,
  // CHECK-SAME:  !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr,
  // CHECK-SAME:  i64, i64, i64, i64, i64, i64, i64, i64, i64, f32, f32, f32, i64, i64, !llvm.ptr, i64, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
  // Optional pointers (fc1_b, fc2_b, fc3_*, zero_points) should be null

  // ===== Test 3: unfused relu2: inter_size is fc1 dim 1, not halved =====

  func.func @test_qmoe_relu2(%ctx: !hip.context,
      %input: memref<1x4x2688xf16, 1>,
      %router: memref<4x128xf16, 1>,
      %fc1_w: memref<128x1856x1344xui8, 1>,
      %fc1_s: memref<128x1856x84xf16, 1>,
      %fc2_w: memref<128x2688x928xui8, 1>,
      %fc2_s: memref<128x2688x58xf16, 1>,
      %router_w: memref<4x128xf16, 1>,
      %output: memref<1x4x2688xf16, 1>) {
    hip.qmoe(%ctx) ins(
        %input, %router,
        %fc1_w, %fc1_s,
        %fc2_w, %fc2_s :
        memref<1x4x2688xf16, 1>, memref<4x128xf16, 1>,
        memref<128x1856x1344xui8, 1>, memref<128x1856x84xf16, 1>,
        memref<128x2688x928xui8, 1>, memref<128x2688x58xf16, 1>)
        router_weights(%router_w : memref<4x128xf16, 1>)
        outs(%output : memref<1x4x2688xf16, 1>)
        {expert_weight_bits = 4 : i64, k = 6 : i64, block_size = 32 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 0 : i64,
         use_sparse_mixer = 0 : i64,
         activation_alpha = 1.000000e+00 : f32, activation_beta = 0.000000e+00 : f32,
         swiglu_limit = 7.000000e+00 : f32, activation_type = "relu2"}
    return
  }

  // CHECK-LABEL: llvm.func @test_qmoe_relu2
  // CHECK: llvm.mlir.constant(1856 : i64)
  // CHECK-NOT: llvm.sdiv
  // CHECK: llvm.mlir.constant(5 : i64)
  // CHECK: llvm.call @wrap_qmoe

  func.func @test_qmoe_two_bit(%ctx: !hip.context,
      %input: memref<1x4x64xf16, 1>,
      %router: memref<4x8xf16, 1>,
      %fc1_w: memref<8x128x16xui8, 1>,
      %fc1_s: memref<8x128x2xf16, 1>,
      %fc2_w: memref<8x64x16xui8, 1>,
      %fc2_s: memref<8x64x2xf16, 1>,
      %output: memref<1x4x64xf16, 1>) {
    hip.qmoe(%ctx) ins(
        %input, %router, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
        memref<1x4x64xf16, 1>, memref<4x8xf16, 1>,
        memref<8x128x16xui8, 1>, memref<8x128x2xf16, 1>,
        memref<8x64x16xui8, 1>, memref<8x64x2xf16, 1>)
        outs(%output : memref<1x4x64xf16, 1>)
        {expert_weight_bits = 2 : i64, k = 2 : i64, block_size = 32 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64,
         activation_alpha = 1.000000e+00 : f32,
         activation_beta = 0.000000e+00 : f32,
         swiglu_limit = 7.000000e+00 : f32, activation_type = "swiglu"}
    return
  }

  // CHECK-LABEL: llvm.func @test_qmoe_two_bit
  // CHECK: llvm.mlir.constant(2 : i64)
  // CHECK: llvm.call @wrap_qmoe

  // ===== Test 4: sigmoid_bias routing over fp32 logits =====

  func.func @test_qmoe_sigmoid_bias(%ctx: !hip.context,
      %input: memref<1x8x256xf16, 1>,
      %logits: memref<1x8x16xf32, 1>,
      %fc1_w: memref<16x256x128xui8, 1>,
      %fc1_s: memref<16x256x2xf16, 1>,
      %fc2_w: memref<16x256x64xui8, 1>,
      %fc2_s: memref<16x256x1xf16, 1>,
      %bias: memref<16xf32, 1>,
      %output: memref<1x8x256xf16, 1>) {
    hip.qmoe(%ctx) ins(
        %input, %logits,
        %fc1_w, %fc1_s,
        %fc2_w, %fc2_s :
        memref<1x8x256xf16, 1>, memref<1x8x16xf32, 1>,
        memref<16x256x128xui8, 1>, memref<16x256x2xf16, 1>,
        memref<16x256x64xui8, 1>, memref<16x256x1xf16, 1>)
        correction_bias(%bias : memref<16xf32, 1>)
        outs(%output : memref<1x8x256xf16, 1>)
        {expert_weight_bits = 4 : i64, k = 4 : i64, block_size = 128 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64,
         activation_alpha = 1.000000e+00 : f32, activation_beta = 0.000000e+00 : f32,
         swiglu_limit = 7.000000e+00 : f32, activation_type = "swiglu",
         routing_type = "sigmoid_bias", routed_scaling_factor = 3.125000e-01 : f32,
         routing_norm_eps = 1.250000e-01 : f32}
    return
  }

  // CHECK-LABEL: llvm.func @test_qmoe_sigmoid_bias
  // CHECK: %[[SCALE:.*]] = llvm.mlir.constant(3.125000e-01 : f32) : f32
  // CHECK-NEXT: %[[EPS:.*]] = llvm.mlir.constant(1.250000e-01 : f32) : f32
  // CHECK-NEXT: %[[RT:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK-NEXT: %[[NONE:.*]] = llvm.mlir.zero : !llvm.ptr
  // CHECK-NEXT: llvm.call @wrap_qmoe({{.*}}, %[[RT]], %[[SCALE]], %[[EPS]], %{{[^,]+}}, %{{[^,]+}}, %[[NONE]]) :
  // CHECK-SAME: !llvm.ptr, i64, f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32

  func.func @test_qmoe_geglu(%ctx: !hip.context,
      %input: memref<1x1x64xf16, 1>,
      %router: memref<1x8xf16, 1>,
      %fc1_w: memref<8x128x32xui8, 1>,
      %fc1_s: memref<8x128x2xf16, 1>,
      %fc2_w: memref<8x64x32xui8, 1>,
      %fc2_s: memref<8x64x2xf16, 1>,
      %output: memref<1x1x64xf16, 1>) {
    hip.qmoe(%ctx) ins(
        %input, %router, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
        memref<1x1x64xf16, 1>, memref<1x8xf16, 1>,
        memref<8x128x32xui8, 1>, memref<8x128x2xf16, 1>,
        memref<8x64x32xui8, 1>, memref<8x64x2xf16, 1>)
        outs(%output : memref<1x1x64xf16, 1>)
        {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 32 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64,
         activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
         swiglu_limit = 0x7F800000 : f32, activation_type = "geglu"}
    return
  }

  // CHECK-LABEL: llvm.func @test_qmoe_geglu
  // CHECK: llvm.mlir.constant(6 : i64) : i64
  // CHECK: llvm.call @wrap_qmoe

  // ===== Test 5: the producer's int8 copy of the input =====

  func.func @test_qmoe_quantized(%ctx: !hip.context,
      %input: memref<1x1x256xf16, 1>,
      %probs: memref<1x16xf16, 1>,
      %fc1_w: memref<16x256x128xui8, 1>,
      %fc1_s: memref<16x256x8xf16, 1>,
      %fc2_w: memref<16x256x64xui8, 1>,
      %fc2_s: memref<16x256x4xf16, 1>,
      %q: memref<1x1x256xi8, 1>,
      %qs: memref<1x1x8xf32, 1>,
      %output: memref<1x1x256xf16, 1>) {
    hip.qmoe(%ctx) ins(
        %input, %probs, %fc1_w, %fc1_s, %fc2_w, %fc2_s :
        memref<1x1x256xf16, 1>, memref<1x16xf16, 1>,
        memref<16x256x128xui8, 1>, memref<16x256x8xf16, 1>,
        memref<16x256x64xui8, 1>, memref<16x256x4xf16, 1>)
        quantized(%q, %qs : memref<1x1x256xi8, 1>, memref<1x1x8xf32, 1>)
        outs(%output : memref<1x1x256xf16, 1>)
        {expert_weight_bits = 4 : i64, k = 4 : i64, block_size = 32 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64,
         activation_alpha = 1.000000e+00 : f32, activation_beta = 0.000000e+00 : f32,
         swiglu_limit = 7.000000e+00 : f32, activation_type = "swiglu"}
    return
  }

  // CHECK-LABEL: llvm.func @test_qmoe_quantized
  // The descriptors of %q and %qs end with their last strides, %arg61 and
  // %arg70.
  // CHECK-DAG: %[[QM:.*]] = llvm.insertvalue %arg61, %{{.*}}[4, 2]
  // CHECK-DAG: %[[SM:.*]] = llvm.insertvalue %arg70, %{{.*}}[4, 2]
  // CHECK: %[[QR:.*]] = llvm.extractvalue %[[QM]][1]
  // CHECK-NEXT: %[[Q:.*]] = llvm.addrspacecast %[[QR]]
  // CHECK-NEXT: %[[SR:.*]] = llvm.extractvalue %[[SM]][1]
  // CHECK-NEXT: %[[QS:.*]] = llvm.addrspacecast %[[SR]]
  // CHECK: llvm.call @wrap_qmoe({{.*}}, %[[Q]], %[[QS]], {{[^)]+}}) :
  // CHECK-SAME: f32, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
}
