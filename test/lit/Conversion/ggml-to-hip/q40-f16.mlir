// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// Packed weights keep their logical FP32 decode type; the complete
// MatMulNBits route keeps FP16 activations and output, and accepts a
// packed Q4_0 constant only when the backend has attached its weight cache.
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s
// RUN: sed 's/ggml.q40_matmul_nbits,//' %s | not hip-mlir-opt --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=NO-CACHE
// RUN: sed 's/storage = "q4_0"/storage = "q8_0"/; s/nb = \[18, 144, 9360, 9360\]/nb = [34, 272, 17680, 17680]/' %s | not hip-mlir-opt --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=NO-CACHE
//
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.cast
// CHECK: hip.q40_matmul_nbits
// CHECK-SAME: tensor<1x1x128x256xf16>
// CHECK-SAME: tensor<9360xui8>
// CHECK-SAME: tensor<1x1x128x65xf16>
// CHECK-SAME: K = 256
// CHECK-SAME: N = 65
// CHECK-NOT: hip.cast
// CHECK-NOT: hip.kquant_matmul
// CHECK: return
// NO-CACHE: FP16 packed graph requires one Q4_0 matrix and an attached MatMulNBits cache
#weight = #ggml.layout<ne = [256, 65, 1, 1], nb = [18, 144, 9360, 9360], offset = 0, storage = "q4_0">
#input = #ggml.layout<ne = [256, 128, 1, 1], nb = [2, 512, 65536, 65536], offset = 0>
#output = #ggml.layout<ne = [65, 128, 1, 1], nb = [2, 130, 16640, 16640], offset = 0>
module attributes {ggml.q40_matmul_nbits, ggml.schema = "hip-ggml-graph-v1"} {
  func.func @main_graph(
      %w: tensor<1x1x65x256xf32, #weight> {ggml.io_kind = "runtime", ggml.io_name = "runtime.0", ggml.source_kind = "constant"},
      %a: tensor<1x1x128x256xf16, #input> {ggml.io_kind = "runtime", ggml.io_name = "runtime.1", ggml.source_kind = "input"})
      -> (tensor<1x1x128x65xf16, #output> {ggml.io_kind = "model_output", ggml.io_name = "output.0"}) {
    %r = ggml.mul_mat %w, %a {precision = #ggml.compute_precision<default>, hint = 0 : i64} :
      (tensor<1x1x65x256xf32, #weight>, tensor<1x1x128x256xf16, #input>) -> tensor<1x1x128x65xf16, #output>
    return %r : tensor<1x1x128x65xf16, #output>
  }
}
