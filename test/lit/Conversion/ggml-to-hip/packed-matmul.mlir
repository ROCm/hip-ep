// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// A matmul whose weight is a packed model constant becomes hip.matmul_packed
// only when its encoding is in `packed-encodings`; otherwise, and for a
// weight that is not a dense row-major constant, the native lowering stays.
//
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=NATIVE
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip="packed-encodings=q4_K" | FileCheck %s --check-prefix=PACKED
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip="packed-encodings=q4_0,q5_K" | FileCheck %s --check-prefix=NATIVE
// RUN: sed '/^#weight /s/144, 144, 9360, 9360/144, 160, 10400, 10400/' %s | hip-mlir-opt --hip-add-context-arg --convert-ggml-to-hip="packed-encodings=q4_K" | FileCheck %s --check-prefix=NATIVE
// RUN: sed '/^#weight /s/offset = 0/offset = 144/' %s | hip-mlir-opt --hip-add-context-arg --convert-ggml-to-hip="packed-encodings=q4_K" | FileCheck %s --check-prefix=NATIVE
// RUN: sed '/^      %w:/s/"constant"/"input"/' %s | hip-mlir-opt --hip-add-context-arg --convert-ggml-to-hip="packed-encodings=q4_K" | FileCheck %s --check-prefix=NATIVE
// RUN: sed '/^#weight /s/q4_K/q4_0/; /^#weight /s/144, 144, 9360, 9360/18, 144, 9360, 9360/' %s | hip-mlir-opt --hip-add-context-arg --convert-ggml-to-hip="packed-encodings=q4_0" | FileCheck %s --check-prefix=Q40
// RUN: sed '/^#weight /s/q4_K/iq2_xxs/; /^#weight /s/144, 144, 9360, 9360/66, 66, 4290, 4290/' %s | hip-mlir-opt --hip-add-context-arg --convert-ggml-to-hip="packed-encodings=iq2_xxs" | FileCheck %s --check-prefix=IQ2

// PACKED: hip.matmul_packed
// PACKED-SAME: K = 256
// PACKED-SAME: N = 65
// PACKED-SAME: arithmetic = #hip.arithmetic<f16_operands_f32_accumulate_reassoc>
// PACKED-SAME: encoding = "q4_K"
// PACKED-SAME: group_size = 256
// PACKED-NOT: hip.kquant_matmul
// NATIVE-NOT: hip.matmul_packed
// NATIVE: hip.kquant_matmul
// NATIVE-NOT: hip.matmul_packed
// Q40: hip.matmul_packed
// Q40-SAME: encoding = "q4_0"
// Q40-SAME: group_size = 32
// IQ2: hip.matmul_packed
// IQ2-SAME: encoding = "iq2_xxs"
#weight = #ggml.layout<ne = [256, 65, 1, 1], nb = [144, 144, 9360, 9360], offset = 0, storage = "q4_K">
#input = #ggml.layout<ne = [256, 128, 1, 1], nb = [4, 1024, 131072, 131072], offset = 0>
#output = #ggml.layout<ne = [65, 128, 1, 1], nb = [4, 260, 33280, 33280], offset = 0>
module attributes {ggml.schema = "hip-ggml-graph-v1"} {
  func.func @main_graph(
      %w: tensor<1x1x65x256xf32, #weight> {ggml.io_kind = "runtime", ggml.io_name = "runtime.0", ggml.source_kind = "constant"},
      %a: tensor<1x1x128x256xf32, #input> {ggml.io_kind = "runtime", ggml.io_name = "runtime.1", ggml.source_kind = "input"})
      -> (tensor<1x1x128x65xf32, #output> {ggml.io_kind = "model_output", ggml.io_name = "output.0"}) {
    %r = ggml.mul_mat %w, %a {precision = #ggml.compute_precision<default>, hint = 0 : i64} :
      (tensor<1x1x65x256xf32, #weight>, tensor<1x1x128x256xf32, #input>) -> tensor<1x1x128x65xf32, #output>
    return %r : tensor<1x1x128x65xf32, #output>
  }
}
