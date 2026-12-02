// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Separate Page operands can come from non-contiguous projection slices.
// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s
// CHECK: module attributes {
// CHECK-SAME: hipdnn.input_count = 6
// CHECK-SAME: hipdnn.output_count = 3
// CHECK: llvm.func @wrap_paged_attention
// CHECK: llvm.call @wrap_paged_attention
// CHECK: llvm.func @inference_compute
// CHECK: llvm.call @hipdnn_ep_state_read_and_clear_error_flag
// CHECK-NOT: onnx.Split
// CHECK-NOT: hip.paged_attention
module {
  func.func @main_graph(
      %qkv: tensor<4x512xf16> {onnx.name = "projection"},
      %arg3: tensor<8x16x2x64xf16> {onnx.name = "key_cache"},
      %arg4: tensor<8x16x2x64xf16> {onnx.name = "value_cache"},
      %arg5: tensor<2xi32> {onnx.name = "cumulative_sequence_length"},
      %arg6: tensor<1xi32> {onnx.name = "past_seqlens"},
      %arg7: tensor<1x8xi32> {onnx.name = "block_table"})
      -> (tensor<4x256xf16> {onnx.name = "output"},
          tensor<8x16x2x64xf16> {onnx.name = "key_cache_out"},
          tensor<8x16x2x64xf16> {onnx.name = "value_cache_out"}) {
    %lengths = "onnx.Constant"() {value = dense<[256, 128, 128]> : tensor<3xi64>} : () -> tensor<3xi64>
    %q, %k, %v = "onnx.Split"(%qkv, %lengths) {axis = 1 : si64}
        : (tensor<4x512xf16>, tensor<3xi64>)
        -> (tensor<4x256xf16>, tensor<4x128xf16>, tensor<4x128xf16>)
    %0:3 = "onnx.Custom"(%q, %k, %v, %arg3, %arg4, %arg5, %arg6, %arg7)
        <{function_name = "PagedAttention"}>
        {domain_name = "com.microsoft",
         num_heads = 4 : si64,
         kv_num_heads = 2 : si64,
         onnx_node_name = "paged_attn_0"}
        : (tensor<4x256xf16>, tensor<4x128xf16>, tensor<4x128xf16>,
           tensor<8x16x2x64xf16>, tensor<8x16x2x64xf16>, tensor<2xi32>,
           tensor<1xi32>, tensor<1x8xi32>)
        -> (tensor<4x256xf16>, tensor<8x16x2x64xf16>, tensor<8x16x2x64xf16>)
    "onnx.Return"(%0#0, %0#1, %0#2)
        : (tensor<4x256xf16>, tensor<8x16x2x64xf16>, tensor<8x16x2x64xf16>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}
