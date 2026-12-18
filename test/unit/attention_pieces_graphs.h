/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// main_graph functions that hold an attention as separate ops, one for each
// form test_rocmlir_attention_pieces.cpp checks. B = 2, N = 4, S = T = 16,
// H = 8 unless a form needs other sizes.

#ifndef HIP_TEST_UNIT_ATTENTION_PIECES_GRAPHS_H
#define HIP_TEST_UNIT_ATTENTION_PIECES_GRAPHS_H

// clang-format off

constexpr const char *kPlain = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kF32 = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf32>, %k: tensor<2x4x8x16xf32>, %v: tensor<2x4x16x8xf32>)
    -> tensor<2x4x16x8xf32> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf32>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf32>, tensor<2x4x8x16xf32>)
      outs(%e1 : tensor<2x4x16x16xf32>) : tensor<2x4x16x16xf32>
  %e3 = tensor.empty() : tensor<2x4x16x16xf32>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf32>)
      outs(%e3 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  %e5 = tensor.empty() : tensor<2x4x16x8xf32>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf32>, tensor<2x4x16x8xf32>)
      outs(%e5 : tensor<2x4x16x8xf32>) : tensor<2x4x16x8xf32>
  return %mm6 : tensor<2x4x16x8xf32>
}
)mlir";

constexpr const char *kBf16 = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xbf16>, %k: tensor<2x4x8x16xbf16>, %v: tensor<2x4x16x8xbf16>)
    -> tensor<2x4x16x8xbf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xbf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xbf16>, tensor<2x4x8x16xbf16>)
      outs(%e1 : tensor<2x4x16x16xbf16>) : tensor<2x4x16x16xbf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xbf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xbf16>)
      outs(%e3 : tensor<2x4x16x16xbf16>) -> tensor<2x4x16x16xbf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xbf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xbf16>, tensor<2x4x16x8xbf16>)
      outs(%e5 : tensor<2x4x16x8xbf16>) : tensor<2x4x16x8xbf16>
  return %mm6 : tensor<2x4x16x8xbf16>
}
)mlir";

constexpr const char *kRank3 = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<8x16x8xf16>, %k: tensor<8x8x16xf16>, %v: tensor<8x16x8xf16>)
    -> tensor<8x16x8xf16> {
  %e1 = tensor.empty() : tensor<8x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<8x16x8xf16>, tensor<8x8x16xf16>)
      outs(%e1 : tensor<8x16x16xf16>) : tensor<8x16x16xf16>
  %e3 = tensor.empty() : tensor<8x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<8x16x16xf16>)
      outs(%e3 : tensor<8x16x16xf16>) -> tensor<8x16x16xf16>
  %e5 = tensor.empty() : tensor<8x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<8x16x16xf16>, tensor<8x16x8xf16>)
      outs(%e5 : tensor<8x16x8xf16>) : tensor<8x16x8xf16>
  return %mm6 : tensor<8x16x8xf16>
}
)mlir";

constexpr const char *kKRows = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x16x8xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x16x8xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) {transB = 1 : i64} : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kScaleMul = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%m5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kScaleDiv = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<2.828125e+00> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %d5 = hip.div(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%d5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kScaleReciprocal = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<8.0> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<f16>
  %r5 = hip.reciprocal(%ctx) ins(%c3 : tensor<f16>) outs(%e4 : tensor<f16>)
      : tensor<f16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %m7 = hip.mul(%ctx) ins(%mm2, %r5 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %p9 = hip.miopen.softmax(%ctx) ins(%m7 : tensor<2x4x16x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm11 = hip.matmul(%ctx) ins(%p9, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e10 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm11 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kScaleQk = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<5.945313e-01> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x8xf16>
  %m3 = hip.mul(%ctx) ins(%q, %c1 : tensor<2x4x16x8xf16>, tensor<f16>)
      outs(%e2 : tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16>
  %e4 = tensor.empty() : tensor<2x4x8x16xf16>
  %m5 = hip.mul(%ctx) ins(%k, %c1 : tensor<2x4x8x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x8x16xf16>) -> tensor<2x4x8x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm7 = hip.matmul(%ctx) ins(%m3, %m5 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %p9 = hip.miopen.softmax(%ctx) ins(%mm7 : tensor<2x4x16x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm11 = hip.matmul(%ctx) ins(%p9, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e10 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm11 : tensor<2x4x16x8xf16>
}
)mlir";

// A scalar constant that enlarges Q. Behind the product it would scale a
// product that can underflow to zero where the graph has a score, so it is
// not part of the region: it stays on Q, in front of the product.
constexpr const char *kScaleQEnlarges = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<2.0> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x8xf16>
  %m3 = hip.mul(%ctx) ins(%q, %c1 : tensor<2x4x16x8xf16>, tensor<f16>)
      outs(%e2 : tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm7 = hip.matmul(%ctx) ins(%m3, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %p9 = hip.miopen.softmax(%ctx) ins(%mm7 : tensor<2x4x16x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm11 = hip.matmul(%ctx) ins(%p9, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e10 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm11 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kScalePerHead = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %logit_scale: tensor<4x1x1xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %m4 = hip.mul(%ctx) ins(%mm2, %logit_scale : tensor<2x4x16x16xf16>, tensor<4x1x1xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%m4 : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%p6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}
)mlir";

// A scalar behind the tensor scale stays behind it in the kernel, as in the
// graph: here one that shrinks the scores.
constexpr const char *kScalePerHeadThenShrink = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %logit_scale: tensor<4x1x1xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %m4 = hip.mul(%ctx) ins(%mm2, %logit_scale : tensor<2x4x16x16xf16>, tensor<4x1x1xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %cs = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %es = tensor.empty() : tensor<2x4x16x16xf16>
  %ms = hip.mul(%ctx) ins(%m4, %cs : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%es : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%ms : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%p6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}
)mlir";

// The same with a scalar that enlarges the scores.
constexpr const char *kScalePerHeadThenEnlarge = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %logit_scale: tensor<4x1x1xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %m4 = hip.mul(%ctx) ins(%mm2, %logit_scale : tensor<2x4x16x16xf16>, tensor<4x1x1xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %cs = hip.constant {value = dense<2.0> : tensor<f16>} : tensor<f16>
  %es = tensor.empty() : tensor<2x4x16x16xf16>
  %ms = hip.mul(%ctx) ins(%m4, %cs : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%es : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%ms : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%p6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}
)mlir";

// Key flags behind a reshape, as an exporter unsqueezes a [B, T] bool mask:
// the kernel argument is the source of the view, a ui8 tensor.
constexpr const char *kFlagsKeyViewed = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %mask: tensor<2x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %pad = tensor.expand_shape %mask [[0], [1, 2, 3]] output_shape [2, 1, 1, 16]
      : tensor<2x16xui8> into tensor<2x1x1x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";

// Two scalar scales that move the scores the same way are one factor.
constexpr const char *kScaleChain = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %ca = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %ea = tensor.empty() : tensor<2x4x16x16xf16>
  %sa = hip.mul(%ctx) ins(%mm2, %ca : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%ea : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %cb = hip.constant {value = dense<0.25> : tensor<f16>} : tensor<f16>
  %eb = tensor.empty() : tensor<2x4x16x16xf16>
  %sb = hip.mul(%ctx) ins(%sa, %cb : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%eb : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%sb : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}
)mlir";

// Scalar scales that go down and up again: the graph rounds between them,
// so a step can underflow (scores times 2^-100, 2^-100, 2^100, 2^100 are 0
// in f32) where the one factor of the kernel keeps the scores.
constexpr const char *kScaleDownUp = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %ca = hip.constant {value = dense<0.125> : tensor<f16>} : tensor<f16>
  %ea = tensor.empty() : tensor<2x4x16x16xf16>
  %sa = hip.mul(%ctx) ins(%mm2, %ca : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%ea : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %cb = hip.constant {value = dense<8.0> : tensor<f16>} : tensor<f16>
  %eb = tensor.empty() : tensor<2x4x16x16xf16>
  %sb = hip.mul(%ctx) ins(%sa, %cb : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%eb : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%sb : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kTerms = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %bias: tensor<1x4x16x16xf16>, %mask: tensor<2x1x1x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %a7 = hip.add(%ctx) ins(%m5, %bias : tensor<2x4x16x16xf16>, tensor<1x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %a9 = hip.add(%ctx) ins(%a7, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x16xf16>
  %p11 = hip.miopen.softmax(%ctx) ins(%a9 : tensor<2x4x16x16xf16>)
      outs(%e10 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e12 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm13 = hip.matmul(%ctx) ins(%p11, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e12 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm13 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kTermTwice = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %mask: tensor<2x1x1x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %a4 = hip.add(%ctx) ins(%mm2, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %a6 = hip.add(%ctx) ins(%a4, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%a6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kTermWindow = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<4x4x16x8xf16>, %k: tensor<4x4x8x16xf16>, %v: tensor<4x4x16x8xf16>, %window: tensor<1x2x1x16x16xf16>)
    -> tensor<4x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<4x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<4x4x16x8xf16>, tensor<4x4x8x16xf16>)
      outs(%e1 : tensor<4x4x16x16xf16>) : tensor<4x4x16x16xf16>
  %rs3 = tensor.expand_shape %mm2 [[0, 1], [2], [3], [4]] output_shape [2, 2, 4, 16, 16]
      : tensor<4x4x16x16xf16> into tensor<2x2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x2x4x16x16xf16>
  %a5 = hip.add(%ctx) ins(%rs3, %window : tensor<2x2x4x16x16xf16>, tensor<1x2x1x16x16xf16>)
      outs(%e4 : tensor<2x2x4x16x16xf16>) -> tensor<2x2x4x16x16xf16>
  %rs6 = tensor.collapse_shape %a5 [[0, 1], [2], [3], [4]]
      : tensor<2x2x4x16x16xf16> into tensor<4x4x16x16xf16>
  %e7 = tensor.empty() : tensor<4x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%rs6 : tensor<4x4x16x16xf16>)
      outs(%e7 : tensor<4x4x16x16xf16>) -> tensor<4x4x16x16xf16>
  %e9 = tensor.empty() : tensor<4x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<4x4x16x16xf16>, tensor<4x4x16x8xf16>)
      outs(%e9 : tensor<4x4x16x8xf16>) : tensor<4x4x16x8xf16>
  return %mm10 : tensor<4x4x16x8xf16>
}
)mlir";

constexpr const char *kTermDecomposed = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x16x8xf16>, %k: tensor<2x8x16xf16>, %v: tensor<2x16x8xf16>, %rel_h: tensor<2x4x4x4x1xf16>, %rel_w: tensor<2x4x4x1x4xf16>)
    -> tensor<2x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x16x8xf16>, tensor<2x8x16xf16>)
      outs(%e1 : tensor<2x16x16xf16>) : tensor<2x16x16xf16>
  %rs3 = tensor.expand_shape %mm2 [[0], [1, 2], [3, 4]] output_shape [2, 4, 4, 4, 4]
      : tensor<2x16x16xf16> into tensor<2x4x4x4x4xf16>
  %e4 = tensor.empty() : tensor<2x4x4x4x4xf16>
  %a5 = hip.add(%ctx) ins(%rs3, %rel_h : tensor<2x4x4x4x4xf16>, tensor<2x4x4x4x1xf16>)
      outs(%e4 : tensor<2x4x4x4x4xf16>) -> tensor<2x4x4x4x4xf16>
  %e6 = tensor.empty() : tensor<2x4x4x4x4xf16>
  %a7 = hip.add(%ctx) ins(%a5, %rel_w : tensor<2x4x4x4x4xf16>, tensor<2x4x4x1x4xf16>)
      outs(%e6 : tensor<2x4x4x4x4xf16>) -> tensor<2x4x4x4x4xf16>
  %rs8 = tensor.collapse_shape %a7 [[0], [1, 2], [3, 4]]
      : tensor<2x4x4x4x4xf16> into tensor<2x16x16xf16>
  %e9 = tensor.empty() : tensor<2x16x16xf16>
  %p10 = hip.miopen.softmax(%ctx) ins(%rs8 : tensor<2x16x16xf16>)
      outs(%e9 : tensor<2x16x16xf16>) -> tensor<2x16x16xf16>
  %e11 = tensor.empty() : tensor<2x16x8xf16>
  %mm12 = hip.matmul(%ctx) ins(%p10, %v : tensor<2x16x16xf16>, tensor<2x16x8xf16>)
      outs(%e11 : tensor<2x16x8xf16>) : tensor<2x16x8xf16>
  return %mm12 : tensor<2x16x8xf16>
}
)mlir";

constexpr const char *kCausalAdd = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %c6 = hip.constant {value = dense<[[[[0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]]]> : tensor<1x1x16x16xf16>} : tensor<1x1x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %a8 = hip.add(%ctx) ins(%m5, %c6 : tensor<2x4x16x16xf16>, tensor<1x1x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x16xf16>
  %p10 = hip.miopen.softmax(%ctx) ins(%a8 : tensor<2x4x16x16xf16>)
      outs(%e9 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e11 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm12 = hip.matmul(%ctx) ins(%p10, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e11 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm12 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kCausalWhere = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<[[[[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]]]> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c4 = hip.constant {value = dense<-1.0e4> : tensor<f16>} : tensor<f16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %w6 = hip.where(%ctx) ins(%c1, %mm3, %c4 :
      tensor<1x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%w6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}
)mlir";

// A causal mask and key flags, both a hip.where that fills with -inf: each
// drops its keys, in any order.
constexpr const char *kCausalFlags = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<[[[[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]]]> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c4 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %w6 = hip.where(%ctx) ins(%c1, %mm3, %c4 :
      tensor<1x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %cf = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %ef = tensor.empty() : tensor<2x4x16x16xf16>
  %wf = hip.where(%ctx) ins(%pad, %cf, %w6 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%ef : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%wf : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}
)mlir";

// A causal mask, then flags whose fill value 0 does not mask: a flagged key
// behind the query gets a score again, so the causal mask is not the one of
// the kernel. The triangle stays outside the region and is read as flags.
constexpr const char *kCausalThenWeakFlags = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<[[[[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]]]> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c4 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %w6 = hip.where(%ctx) ins(%c1, %mm3, %c4 :
      tensor<1x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %cf = hip.constant {value = dense<0.0> : tensor<f16>} : tensor<f16>
  %ef = tensor.empty() : tensor<2x4x16x16xf16>
  %wf = hip.where(%ctx) ins(%pad, %cf, %w6 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%ef : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%wf : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}
)mlir";

// The same with a finite fill of the causal mask, -10000. The kernel drops
// the keys behind the query all the same.
constexpr const char *kCausalFiniteFillFlags = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<[[[[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]]]> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c4 = hip.constant {value = dense<-1.0e4> : tensor<f16>} : tensor<f16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %w6 = hip.where(%ctx) ins(%c1, %mm3, %c4 :
      tensor<1x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %cf = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %ef = tensor.empty() : tensor<2x4x16x16xf16>
  %wf = hip.where(%ctx) ins(%pad, %cf, %w6 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%ef : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%wf : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kCausalWhereUpper = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<[[[[0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]]]> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
  %c2 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm4 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %w6 = hip.where(%ctx) ins(%c1, %c2, %mm4 :
      tensor<1x1x16x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%w6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kCausalWeakFill = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<[[[[0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]]]> : tensor<1x1x16x16xf16>} : tensor<1x1x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %a5 = hip.add(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<1x1x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%a5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kFlagsKey = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kFlagsQueryKey = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %keep: tensor<2x1x16x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%keep, %mm2, %c3 :
      tensor<2x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kWhereAdded = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<-1.0e4> : tensor<f16>} : tensor<f16>
  %c2 = hip.constant {value = dense<0.0> : tensor<f16>} : tensor<f16>
  %e3 = tensor.empty() : tensor<2x1x1x16xf16>
  %w4 = hip.where(%ctx) ins(%pad, %c1, %c2 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<f16>)
      outs(%e3 : tensor<2x1x1x16xf16>) : tensor<2x1x1x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm6 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %a8 = hip.add(%ctx) ins(%mm6, %w4 : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x16xf16>
  %p10 = hip.miopen.softmax(%ctx) ins(%a8 : tensor<2x4x16x16xf16>)
      outs(%e9 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e11 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm12 = hip.matmul(%ctx) ins(%p10, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e11 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm12 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kCastPair = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %mask: tensor<2x1x1x16xf32>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf32>
  %x7 = hip.cast(%ctx) ins(%m5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf32>) {to = 1 : i64} : tensor<2x4x16x16xf32>
  %e8 = tensor.empty() : tensor<2x4x16x16xf32>
  %a9 = hip.add(%ctx) ins(%x7, %mask : tensor<2x4x16x16xf32>, tensor<2x1x1x16xf32>)
      outs(%e8 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  %e10 = tensor.empty() : tensor<2x4x16x16xf32>
  %p11 = hip.miopen.softmax(%ctx) ins(%a9 : tensor<2x4x16x16xf32>)
      outs(%e10 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  %e12 = tensor.empty() : tensor<2x4x16x16xf16>
  %x13 = hip.cast(%ctx) ins(%p11 : tensor<2x4x16x16xf32>)
      outs(%e12 : tensor<2x4x16x16xf16>) {to = 10 : i64} : tensor<2x4x16x16xf16>
  %e14 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm15 = hip.matmul(%ctx) ins(%x13, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e14 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm15 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kHeadsFolded = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<8x16x8xf16>)
    -> tensor<8x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %rs3 = tensor.collapse_shape %mm2 [[0, 1], [2], [3]]
      : tensor<2x4x16x16xf16> into tensor<8x16x16xf16>
  %e4 = tensor.empty() : tensor<8x16x16xf16>
  %p5 = hip.miopen.softmax(%ctx) ins(%rs3 : tensor<8x16x16xf16>)
      outs(%e4 : tensor<8x16x16xf16>) -> tensor<8x16x16xf16>
  %e6 = tensor.empty() : tensor<8x16x8xf16>
  %mm7 = hip.matmul(%ctx) ins(%p5, %v : tensor<8x16x16xf16>, tensor<8x16x8xf16>)
      outs(%e6 : tensor<8x16x8xf16>) : tensor<8x16x8xf16>
  return %mm7 : tensor<8x16x8xf16>
}
)mlir";

// Two attentions of different sizes that read one scale constant, which has
// a serialization order. Each region holds a copy of it.
constexpr const char *kTwoSharedScale = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %k2: tensor<2x4x8x12xf16>, %v2: tensor<2x4x12x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c = hip.constant {serialization_order = 7 : i64, value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %es = tensor.empty() : tensor<2x4x16x16xf16>
  %s = hip.mul(%ctx) ins(%mm2, %c : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%es : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%s : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  %e7 = tensor.empty() : tensor<2x4x16x12xf16>
  %mm8 = hip.matmul(%ctx) ins(%mm6, %k2 : tensor<2x4x16x8xf16>, tensor<2x4x8x12xf16>)
      outs(%e7 : tensor<2x4x16x12xf16>) : tensor<2x4x16x12xf16>
  %et = tensor.empty() : tensor<2x4x16x12xf16>
  %t = hip.mul(%ctx) ins(%mm8, %c : tensor<2x4x16x12xf16>, tensor<f16>)
      outs(%et : tensor<2x4x16x12xf16>) -> tensor<2x4x16x12xf16>
  %e9 = tensor.empty() : tensor<2x4x16x12xf16>
  %p10 = hip.miopen.softmax(%ctx) ins(%t : tensor<2x4x16x12xf16>)
      outs(%e9 : tensor<2x4x16x12xf16>) -> tensor<2x4x16x12xf16>
  %e11 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm12 = hip.matmul(%ctx) ins(%p10, %v2 : tensor<2x4x16x12xf16>, tensor<2x4x12x8xf16>)
      outs(%e11 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm12 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kNeighbours = R"mlir(
func.func @main_graph(%ctx: !hip.context, %x: tensor<2x16x32xf16>, %w: tensor<32x32xf16>, %k0: tensor<2x16x4x8xf16>, %v0: tensor<2x16x4x8xf16>, %res: tensor<2x16x32xf16>, %mask: tensor<2x1x1x16xf16>)
    -> tensor<2x16x32xf16> {
  %e1 = tensor.empty() : tensor<2x16x32xf16>
  %mm2 = hip.matmul(%ctx) ins(%x, %w : tensor<2x16x32xf16>, tensor<32x32xf16>)
      outs(%e1 : tensor<2x16x32xf16>) : tensor<2x16x32xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %rs4 = tensor.expand_shape %mm2 [[0], [1], [2, 3]] output_shape [2, 16, 4, 8]
      : tensor<2x16x32xf16> into tensor<2x16x4x8xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %tr6 = hip.transpose(%ctx) ins(%rs4 : tensor<2x16x4x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x4x16x8xf16>
  %e7 = tensor.empty() : tensor<2x4x8x16xf16>
  %tr8 = hip.transpose(%ctx) ins(%k0 : tensor<2x16x4x8xf16>)
      outs(%e7 : tensor<2x4x8x16xf16>) {perm = [0, 2, 3, 1]} : tensor<2x4x8x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %tr10 = hip.transpose(%ctx) ins(%v0 : tensor<2x16x4x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x4x16x8xf16>
  %e11 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm12 = hip.matmul(%ctx) ins(%tr6, %tr8 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e11 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e13 = tensor.empty() : tensor<2x4x16x16xf16>
  %m14 = hip.mul(%ctx) ins(%mm12, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e13 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e15 = tensor.empty() : tensor<2x4x16x16xf16>
  %a16 = hip.add(%ctx) ins(%m14, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e15 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e17 = tensor.empty() : tensor<2x4x16x16xf16>
  %p18 = hip.miopen.softmax(%ctx) ins(%a16 : tensor<2x4x16x16xf16>)
      outs(%e17 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e19 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm20 = hip.matmul(%ctx) ins(%p18, %tr10 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e19 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  %e21 = tensor.empty() : tensor<2x16x4x8xf16>
  %tr22 = hip.transpose(%ctx) ins(%mm20 : tensor<2x4x16x8xf16>)
      outs(%e21 : tensor<2x16x4x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x16x4x8xf16>
  %rs23 = tensor.collapse_shape %tr22 [[0], [1], [2, 3]]
      : tensor<2x16x4x8xf16> into tensor<2x16x32xf16>
  %e24 = tensor.empty() : tensor<2x16x32xf16>
  %a25 = hip.add(%ctx) ins(%rs23, %res : tensor<2x16x32xf16>, tensor<2x16x32xf16>)
      outs(%e24 : tensor<2x16x32xf16>) -> tensor<2x16x32xf16>
  return %a25 : tensor<2x16x32xf16>
}
)mlir";

constexpr const char *kRank5 = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x2x2x16x8xf16>, %k: tensor<2x2x2x8x16xf16>, %v: tensor<2x2x2x16x8xf16>)
    -> tensor<2x2x2x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x2x2x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x2x2x16x8xf16>, tensor<2x2x2x8x16xf16>)
      outs(%e1 : tensor<2x2x2x16x16xf16>) : tensor<2x2x2x16x16xf16>
  %e3 = tensor.empty() : tensor<2x2x2x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x2x2x16x16xf16>)
      outs(%e3 : tensor<2x2x2x16x16xf16>) -> tensor<2x2x2x16x16xf16>
  %e5 = tensor.empty() : tensor<2x2x2x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x2x2x16x16xf16>, tensor<2x2x2x16x8xf16>)
      outs(%e5 : tensor<2x2x2x16x8xf16>) : tensor<2x2x2x16x8xf16>
  return %mm6 : tensor<2x2x2x16x8xf16>
}
)mlir";

constexpr const char *kQTransposed = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x8x16xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x8x16xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) {transA = 1 : i64} : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kProbabilitiesTransposed = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) {transA = 1 : i64} : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kScaleZero = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<0.0> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%m5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kScaleAfterTerm = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %bias: tensor<1x4x16x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %a4 = hip.add(%ctx) ins(%mm2, %bias : tensor<2x4x16x16xf16>, tensor<1x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %c5 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %m7 = hip.mul(%ctx) ins(%a4, %c5 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %p9 = hip.miopen.softmax(%ctx) ins(%m7 : tensor<2x4x16x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm11 = hip.matmul(%ctx) ins(%p9, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e10 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm11 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kMaskMultiplied = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %bias: tensor<1x4x16x16xf16>, %m: tensor<2x1x1x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %a4 = hip.add(%ctx) ins(%mm2, %bias : tensor<2x4x16x16xf16>, tensor<1x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %m6 = hip.mul(%ctx) ins(%a4, %m : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%m6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kTermGrows = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x4x16x8xf16>, %k: tensor<1x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %bias: tensor<2x4x16x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<1x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<1x4x16x8xf16>, tensor<1x4x8x16xf16>)
      outs(%e1 : tensor<1x4x16x16xf16>) : tensor<1x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %a4 = hip.add(%ctx) ins(%mm2, %bias : tensor<1x4x16x16xf16>, tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%a4 : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%p6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kFlagsWeakFill = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<-100.0> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kFlagsFiniteFill = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0xFBFF> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";

// A fill value of +inf is no value the softmax of a kernel reads.
constexpr const char *kFlagsPositiveFill = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0x7C00> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";


// A constant triangle is a causal mask only with a fill value that masks.
constexpr const char *kCausalWhereWeakFill = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<[[[[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]]]> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c4 = hip.constant {value = dense<-100.0> : tensor<f16>} : tensor<f16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %w6 = hip.where(%ctx) ins(%c1, %mm3, %c4 :
      tensor<1x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%w6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kFlagsPerHead = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x4x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x4x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kCastUnpaired = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf32>)
    -> tensor<2x4x16x8xf32> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf32>
  %x4 = hip.cast(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf32>) {to = 1 : i64} : tensor<2x4x16x16xf32>
  %e5 = tensor.empty() : tensor<2x4x16x16xf32>
  %p6 = hip.miopen.softmax(%ctx) ins(%x4 : tensor<2x4x16x16xf32>)
      outs(%e5 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  %e7 = tensor.empty() : tensor<2x4x16x8xf32>
  %mm8 = hip.matmul(%ctx) ins(%p6, %v : tensor<2x4x16x16xf32>, tensor<2x4x16x8xf32>)
      outs(%e7 : tensor<2x4x16x8xf32>) : tensor<2x4x16x8xf32>
  return %mm8 : tensor<2x4x16x8xf32>
}
)mlir";

constexpr const char *kCastNarrowing = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf32>, %k: tensor<2x4x8x16xf32>, %v: tensor<2x4x16x8xf32>)
    -> tensor<2x4x16x8xf32> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf32>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf32>, tensor<2x4x8x16xf32>)
      outs(%e1 : tensor<2x4x16x16xf32>) : tensor<2x4x16x16xf32>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %x4 = hip.cast(%ctx) ins(%mm2 : tensor<2x4x16x16xf32>)
      outs(%e3 : tensor<2x4x16x16xf16>) {to = 10 : i64} : tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%x4 : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf32>
  %x8 = hip.cast(%ctx) ins(%p6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf32>) {to = 1 : i64} : tensor<2x4x16x16xf32>
  %e9 = tensor.empty() : tensor<2x4x16x8xf32>
  %mm10 = hip.matmul(%ctx) ins(%x8, %v : tensor<2x4x16x16xf32>, tensor<2x4x16x8xf32>)
      outs(%e9 : tensor<2x4x16x8xf32>) : tensor<2x4x16x8xf32>
  return %mm10 : tensor<2x4x16x8xf32>
}
)mlir";

constexpr const char *kProbabilitiesOp = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %drop: tensor<2x4x16x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %m6 = hip.mul(%ctx) ins(%p4, %drop : tensor<2x4x16x16xf16>, tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%m6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kSoftmaxOtherAxis = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %tr4 = hip.transpose(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) {perm = [0, 1, 3, 2]} : tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%tr4 : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %tr8 = hip.transpose(%ctx) ins(%p6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) {perm = [0, 1, 3, 2]} : tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%tr8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kSoftmaxRegrouped = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %rs3 = tensor.expand_shape %mm2 [[0], [1], [2], [3, 4]] output_shape [2, 4, 16, 2, 8]
      : tensor<2x4x16x16xf16> into tensor<2x4x16x2x8xf16>
  %e4 = tensor.empty() : tensor<2x4x16x2x8xf16>
  %p5 = hip.miopen.softmax(%ctx) ins(%rs3 : tensor<2x4x16x2x8xf16>)
      outs(%e4 : tensor<2x4x16x2x8xf16>) -> tensor<2x4x16x2x8xf16>
  %rs6 = tensor.collapse_shape %p5 [[0], [1], [2], [3, 4]]
      : tensor<2x4x16x2x8xf16> into tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%rs6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kRowsRegrouped = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x2x16x8xf16>)
    -> tensor<2x2x32x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %rs5 = tensor.collapse_shape %p4 [[0], [1, 2], [3]]
      : tensor<2x4x16x16xf16> into tensor<2x64x16xf16>
  %rs6 = tensor.expand_shape %rs5 [[0], [1, 2], [3]] output_shape [2, 2, 32, 16]
      : tensor<2x64x16xf16> into tensor<2x2x32x16xf16>
  %e7 = tensor.empty() : tensor<2x2x32x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%rs6, %v : tensor<2x2x32x16xf16>, tensor<2x2x16x8xf16>)
      outs(%e7 : tensor<2x2x32x8xf16>) : tensor<2x2x32x8xf16>
  return %mm8 : tensor<2x2x32x8xf16>
}
)mlir";

constexpr const char *kKShared = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<1x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<1x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}
)mlir";

constexpr const char *kVShared = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<1x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<1x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}
)mlir";

// clang-format on

#endif // HIP_TEST_UNIT_ATTENTION_PIECES_GRAPHS_H
