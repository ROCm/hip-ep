// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The op report (HIPDNN_EP_DEBUG=1) of a ggml graph, and the full list of
// unsupported ops, of which the conversion's own error names only the first.

// RUN: split-file %s %t
// RUN: env HIPDNN_EP_DEBUG=1 hip-compiler %t/good.mlir -o %t/good.bc 2>&1 | FileCheck %s --check-prefix=GOOD
// RUN: env HIPDNN_EP_DEBUG=1 not hip-compiler %t/bad.mlir -o %t/bad.bc 2>&1 | FileCheck %s --check-prefix=BAD

// GOOD:      [hip-ep report] GGML: 2 ops (1 types) -> 2 HIP ops after conversion -> 2 after optimization
// GOOD-NEXT: ONE HIP OP: 2 of 2 ops
// GOOD-NEXT: 2 add -> add

// BAD:      [hip-ep report] GGML: 3 ops (2 types) -> compile FAILED in convert-ggml-to-hip
// BAD-NEXT: UNSUPPORTED{{:}} 2 of 3 ops cannot be converted
// BAD-NEXT: 2 mul_mat{{$}}
// BAD-NOT:  add

//--- good.mlir
#dense = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>
module attributes {ggml.schema = "hip-ggml-graph-v1"} {
  func.func @main_graph(
      %a: tensor<1x1x1x4xf32, #dense> {ggml.io_kind = "runtime", ggml.io_name = "runtime.0", ggml.source_kind = "input"},
      %b: tensor<1x1x1x4xf32, #dense> {ggml.io_kind = "runtime", ggml.io_name = "runtime.1", ggml.source_kind = "input"})
      -> (tensor<1x1x1x4xf32, #dense> {ggml.io_kind = "model_output", ggml.io_name = "output.0"}) {
    %0 = "ggml.add"(%a, %b) : (tensor<1x1x1x4xf32, #dense>, tensor<1x1x1x4xf32, #dense>) -> tensor<1x1x1x4xf32, #dense>
    %1 = "ggml.add"(%0, %b) : (tensor<1x1x1x4xf32, #dense>, tensor<1x1x1x4xf32, #dense>) -> tensor<1x1x1x4xf32, #dense>
    return %1 : tensor<1x1x1x4xf32, #dense>
  }
}

//--- bad.mlir
// A quantized weight's product quantizes its activations, which these keep.
#weight = #ggml.layout<ne = [256, 65, 1, 1], nb = [144, 144, 9360, 9360], offset = 0, storage = "q4_K">
#input = #ggml.layout<ne = [256, 128, 1, 1], nb = [4, 1024, 131072, 131072], offset = 0>
#output = #ggml.layout<ne = [65, 128, 1, 1], nb = [4, 260, 33280, 33280], offset = 0>
module attributes {ggml.schema = "hip-ggml-graph-v1"} {
  func.func @main_graph(
      %w: tensor<1x1x65x256xf32, #weight> {ggml.io_kind = "runtime", ggml.io_name = "runtime.0", ggml.source_kind = "constant"},
      %a: tensor<1x1x128x256xf32, #input> {ggml.io_kind = "runtime", ggml.io_name = "runtime.1", ggml.source_kind = "input"},
      %b: tensor<1x1x128x256xf32, #input> {ggml.io_kind = "runtime", ggml.io_name = "runtime.2", ggml.source_kind = "input"})
      -> (tensor<1x1x128x65xf32, #output> {ggml.io_kind = "model_output", ggml.io_name = "output.0"}) {
    %0 = ggml.mul_mat %w, %a {precision = #ggml.compute_precision<default>, hint = 0 : i64, source_precision = #ggml.source_precision<f32>} :
      (tensor<1x1x65x256xf32, #weight>, tensor<1x1x128x256xf32, #input>) -> tensor<1x1x128x65xf32, #output>
    %1 = ggml.mul_mat %w, %b {precision = #ggml.compute_precision<default>, hint = 0 : i64, source_precision = #ggml.source_precision<f32>} :
      (tensor<1x1x65x256xf32, #weight>, tensor<1x1x128x256xf32, #input>) -> tensor<1x1x128x65xf32, #output>
    %2 = "ggml.add"(%0, %1) : (tensor<1x1x128x65xf32, #output>, tensor<1x1x128x65xf32, #output>) -> tensor<1x1x128x65xf32, #output>
    return %2 : tensor<1x1x128x65xf32, #output>
  }
}
