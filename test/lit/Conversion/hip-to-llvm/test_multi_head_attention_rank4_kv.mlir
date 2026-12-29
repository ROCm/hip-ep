// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The runtime reads key and value as [B, seq_kv, hidden]. A rank-4 BNSH key
// would have its sequence length read from the head axis, so conversion must
// fail instead of calling the runtime with misread extents.
// RUN: not hip-mlir-opt --convert-hip-to-llvm %s 2>&1 | FileCheck %s

module {
  func.func @rank4_key(%ctx: !hip.context,
                       %query: memref<1x4x16xf16, 1>,
                       %key: memref<1x2x4x8xf16, 1>,
                       %value: memref<1x4x16xf16, 1>,
                       %output: memref<1x4x16xf16, 1>) {
    hip.multi_head_attention(%ctx)
        ins(%query, %key, %value :
            memref<1x4x16xf16, 1>, memref<1x2x4x8xf16, 1>,
            memref<1x4x16xf16, 1>)
        outs(%output : memref<1x4x16xf16, 1>)
        {num_heads = 2 : i64,
         mask_filter_value = -1.000000e+04 : f32,
         scale = 5.000000e-01 : f32,
         unidirectional = 0 : i64}
    return
  }
}

// CHECK: 'hip.multi_head_attention' op key must be rank-3 [B, S, hidden], got rank 4
// Either form MLIR prints: the op name before "failed to legalize", or inside it.
// CHECK: {{failed to legalize operation 'hip\.multi_head_attention'|'hip\.multi_head_attention' op failed to legalize}}
