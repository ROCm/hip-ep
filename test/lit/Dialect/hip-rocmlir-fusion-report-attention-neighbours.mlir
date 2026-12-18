// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The kernel record of an attention kernel that also holds a view and a
// pointwise op on the query and a residual add on the result: its anchor is
// still hip.multi_head_attention, its ops list every op the kernel took, and
// the host record holds none of them.

// RUN: rm -f %t.jsonl
// RUN: hip-mlir-opt --hip-rocmlir-fusion="report=%t.jsonl" %s -o /dev/null
// RUN: FileCheck %s --input-file=%t.jsonl

// CHECK: {"kind":"host","name":"main_graph","ops":{"func.return":1,"hip.rocmlir":1,"tensor.empty":1}}
// CHECK-NEXT: {"anchor":"hip.multi_head_attention","hash":"{{[0-9a-f]+}}","inputs":["tensor<8x2x32xf16>","tensor<2x6x32xf16>","tensor<2x6x32xf16>","tensor<2x8x32xf16>"],"kind":"kernel","name":"mlir_neg_transpose_multi_head_attention_add_0","ops":{"hip.add":1,"hip.multi_head_attention":1,"hip.neg":1,"hip.transpose":1,"tensor.empty":4,"ub.poison":1},"outputs":["tensor<2x8x32xf16>"]}
// CHECK-NOT: kind

func.func @main_graph(%ctx: !hip.context, %x: tensor<8x2x32xf16>,
                      %k: tensor<2x6x32xf16>, %v: tensor<2x6x32xf16>,
                      %res: tensor<2x8x32xf16>) -> tensor<2x8x32xf16> {
  %en = tensor.empty() : tensor<8x2x32xf16>
  %n = hip.neg(%ctx) ins(%x : tensor<8x2x32xf16>)
      outs(%en : tensor<8x2x32xf16>) : tensor<8x2x32xf16>
  %et = tensor.empty() : tensor<2x8x32xf16>
  %q = hip.transpose(%ctx) ins(%n : tensor<8x2x32xf16>)
      outs(%et : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x6x32xf16>,
          tensor<2x6x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %er = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.add(%ctx) ins(%a, %res : tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%er : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}
