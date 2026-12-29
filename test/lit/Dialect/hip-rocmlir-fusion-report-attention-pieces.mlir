// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The kernel record of an attention that arrived as separate ops names
// hip.rocmlir_attention as its anchor and counts the ops the region holds;
// the host record no longer holds the products or the softmax.

// RUN: rm -f %t.jsonl
// RUN: hip-mlir-opt --hip-rocmlir-fusion="report=%t.jsonl" %s -o /dev/null
// RUN: FileCheck %s --input-file=%t.jsonl

// CHECK: {"kind":"host","name":"main_graph","ops":{"func.return":1,"hip.rocmlir":1,"tensor.empty":1}}
// CHECK-NEXT: {"anchor":"hip.rocmlir_attention","hash":"{{[0-9a-f]+}}","inputs":["tensor<2x4x16x8xf16>","tensor<2x4x8x16xf16>","tensor<2x1x1x16xf16>","tensor<2x4x16x8xf16>"],"kind":"kernel","name":"mlir_attention_0","ops":{"hip.add":1,"hip.constant":1,"hip.matmul":2,"hip.miopen.softmax":1,"hip.mul":1,"hip.rocmlir_attention":1,"hip.yield":1,"tensor.empty":5,"ub.poison":1},"outputs":["tensor<2x4x16x8xf16>"]}
// CHECK-NOT: kind

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>,
                      %k: tensor<2x4x8x16xf16>, %mask: tensor<2x1x1x16xf16>,
                      %v: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  %scale = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<2x4x16x16xf16>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e0 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %m = hip.mul(%ctx) ins(%s, %scale : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e1 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %l = hip.add(%ctx) ins(%m, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p = hip.miopen.softmax(%ctx) ins(%l : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x8xf16>
  %y = hip.matmul(%ctx) ins(%p, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e4 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %y : tensor<2x4x16x8xf16>
}
