// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The kernel record of an attention kernel names hip.multi_head_attention as
// its anchor, and the host record no longer holds the operation.

// RUN: rm -f %t.jsonl
// RUN: hip-mlir-opt --hip-rocmlir-fusion="report=%t.jsonl" %s -o /dev/null
// RUN: FileCheck %s --input-file=%t.jsonl

// CHECK: {"kind":"host","name":"main_graph","ops":{"func.return":1,"hip.rocmlir":1,"tensor.empty":1}}
// CHECK-NEXT: {"anchor":"hip.multi_head_attention","hash":"{{[0-9a-f]+}}","inputs":["tensor<2x8x32xf16>","tensor<2x6x32xf16>","tensor<2x6x32xf16>","tensor<2xi32>"],"kind":"kernel","name":"mlir_multi_head_attention_0","ops":{"hip.multi_head_attention":1,"tensor.empty":1,"ub.poison":1},"outputs":["tensor<2x8x32xf16>"]}
// CHECK-NOT: kind

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x6x32xf16>, %v: tensor<2x6x32xf16>,
                      %lengths: tensor<2xi32>) -> tensor<2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %lengths, %e) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 4 : i64}
      : (!hip.context, tensor<2x8x32xf16>, tensor<2x6x32xf16>,
         tensor<2x6x32xf16>, tensor<2xi32>, tensor<2x8x32xf16>)
      -> tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}
