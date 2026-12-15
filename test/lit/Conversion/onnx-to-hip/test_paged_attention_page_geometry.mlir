// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip --one-shot-bufferize="bufferize-function-boundaries" --assign-op-state-slots --convert-hip-to-llvm | FileCheck %s --check-prefix=LLVM

func.func @main_graph() {
  return
}

// Head-256 separate routing remains on the optimized wrapper regardless of
// static page size; runtime decides generic fallback for distinct outputs.
// CHECK-LABEL: func.func @separate_head256_page32
// CHECK: hip.paged_attention_separate
// CHECK-NOT: hip.paged_attention_generic
// CHECK: return
// LLVM-LABEL: @separate_head256_page32
// LLVM: llvm.call @wrap_paged_attention_separate(
// LLVM-NOT: llvm.call @wrap_paged_attention_generic(
// LLVM: llvm.return
func.func @separate_head256_page32(
    %query: tensor<2x512xf16>, %key: tensor<2x256xf16>,
    %value: tensor<2x256xf16>, %cache_k: tensor<32x32x1x256xf16>,
    %cache_v: tensor<32x32x1x256xf16>, %cu: tensor<2xi32>,
    %past: tensor<1xi32>, %table: tensor<1x32xi32>)
    -> (tensor<2x512xf16>, tensor<32x32x1x256xf16>,
        tensor<32x32x1x256xf16>) {
  %result:3 = "onnx.Custom"(%query, %key, %value, %cache_k, %cache_v,
                           %cu, %past, %table)
      <{function_name = "PagedAttention"}>
      {domain_name = "com.microsoft", num_heads = 2 : si64,
       kv_num_heads = 1 : si64,
       k_cache_dtype = "\00", v_cache_dtype = "\00"}
      : (tensor<2x512xf16>, tensor<2x256xf16>, tensor<2x256xf16>,
         tensor<32x32x1x256xf16>, tensor<32x32x1x256xf16>,
         tensor<2xi32>, tensor<1xi32>, tensor<1x32xi32>)
      -> (tensor<2x512xf16>, tensor<32x32x1x256xf16>,
          tensor<32x32x1x256xf16>)
  return %result#0, %result#1, %result#2 :
      tensor<2x512xf16>, tensor<32x32x1x256xf16>,
      tensor<32x32x1x256xf16>
}

// CHECK-LABEL: func.func @separate_head256_page64
// CHECK: hip.paged_attention_separate
// CHECK-NOT: hip.paged_attention_generic
// CHECK: return
// LLVM-LABEL: @separate_head256_page64
// LLVM: llvm.call @wrap_paged_attention_separate(
// LLVM-NOT: llvm.call @wrap_paged_attention_generic(
// LLVM: llvm.return
func.func @separate_head256_page64(
    %query: tensor<2x512xf16>, %key: tensor<2x256xf16>,
    %value: tensor<2x256xf16>, %cache_k: tensor<16x64x1x256xf16>,
    %cache_v: tensor<16x64x1x256xf16>, %cu: tensor<2xi32>,
    %past: tensor<1xi32>, %table: tensor<1x16xi32>)
    -> (tensor<2x512xf16>, tensor<16x64x1x256xf16>,
        tensor<16x64x1x256xf16>) {
  %result:3 = "onnx.Custom"(%query, %key, %value, %cache_k, %cache_v,
                           %cu, %past, %table)
      <{function_name = "PagedAttention"}>
      {domain_name = "com.microsoft", num_heads = 2 : si64,
       kv_num_heads = 1 : si64,
       k_cache_dtype = "\00", v_cache_dtype = "\00"}
      : (tensor<2x512xf16>, tensor<2x256xf16>, tensor<2x256xf16>,
         tensor<16x64x1x256xf16>, tensor<16x64x1x256xf16>,
         tensor<2xi32>, tensor<1xi32>, tensor<1x16xi32>)
      -> (tensor<2x512xf16>, tensor<16x64x1x256xf16>,
          tensor<16x64x1x256xf16>)
  return %result#0, %result#1, %result#2 :
      tensor<2x512xf16>, tensor<16x64x1x256xf16>,
      tensor<16x64x1x256xf16>
}
