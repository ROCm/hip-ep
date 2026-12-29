// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --verify-diagnostics

// A rank-4 query is [B, N, S, H]. Key and value have that layout too, and the
// inputs defined on [B, S, N * H] operands are not given.

func.func @heads_major(%ctx: !hip.context, %q: tensor<1x2x6x8xf16>,
                       %k: tensor<1x2x5x8xf16>, %v: tensor<1x2x5x8xf16>,
                       %o: tensor<1x6x16xf16>) -> tensor<1x6x16xf16> {
  %r = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<1x2x6x8xf16>, tensor<1x2x5x8xf16>, tensor<1x2x5x8xf16>)
      outs(%o : tensor<1x6x16xf16>) {num_heads = 2 : i64} : tensor<1x6x16xf16>
  return %r : tensor<1x6x16xf16>
}

// -----

func.func @rank3_key(%ctx: !hip.context, %q: tensor<1x2x6x8xf16>,
                     %k: tensor<1x5x16xf16>, %v: tensor<1x2x5x8xf16>,
                     %o: tensor<1x6x16xf16>) -> tensor<1x6x16xf16> {
  // expected-error @+1 {{a rank-4 [B, N, S, H] query needs a rank-4 key and value}}
  %r = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<1x2x6x8xf16>, tensor<1x5x16xf16>, tensor<1x2x5x8xf16>)
      outs(%o : tensor<1x6x16xf16>) {num_heads = 2 : i64} : tensor<1x6x16xf16>
  return %r : tensor<1x6x16xf16>
}

// -----

func.func @id_mask(%ctx: !hip.context, %q: tensor<1x2x6x8xf16>,
                   %k: tensor<1x2x5x8xf16>, %v: tensor<1x2x5x8xf16>,
                   %rows: tensor<6xi64>, %cols: tensor<5xi64>,
                   %o: tensor<1x6x16xf16>) -> tensor<1x6x16xf16> {
  // expected-error @+1 {{a rank-4 [B, N, S, H] query takes no input besides key and value}}
  %r = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<1x2x6x8xf16>, tensor<1x2x5x8xf16>, tensor<1x2x5x8xf16>)
      ids(%rows, %cols : tensor<6xi64>, tensor<5xi64>)
      outs(%o : tensor<1x6x16xf16>) {num_heads = 2 : i64} : tensor<1x6x16xf16>
  return %r : tensor<1x6x16xf16>
}
