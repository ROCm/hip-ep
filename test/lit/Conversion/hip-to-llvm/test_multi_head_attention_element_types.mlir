// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The runtime is told one element size and reads every float buffer as fp16.
// A key, value, bias or output of another element type would be read at the
// wrong width, and an f32 query has no runtime kernel, so conversion must fail
// with the reason instead of calling the runtime.
// RUN: not hip-mlir-opt --split-input-file --convert-hip-to-llvm %s 2>&1 \
// RUN:   | FileCheck %s

module {
  func.func @i8_key(%ctx: !hip.context,
                    %query: memref<1x4x16xf16, 1>,
                    %key: memref<1x4x16xi8, 1>,
                    %value: memref<1x4x16xf16, 1>,
                    %bias: memref<48xf16, 1>,
                    %output: memref<1x4x16xf16, 1>) {
    hip.multi_head_attention(%ctx)
        ins(%query, %key, %value, %bias :
            memref<1x4x16xf16, 1>, memref<1x4x16xi8, 1>,
            memref<1x4x16xf16, 1>, memref<48xf16, 1>)
        outs(%output : memref<1x4x16xf16, 1>)
        {num_heads = 2 : i64,
         mask_filter_value = -1.000000e+04 : f32,
         scale = 5.000000e-01 : f32,
         unidirectional = 0 : i64}
    return
  }
}

// CHECK: 'hip.multi_head_attention' op key has element type 'i8' but the query has 'f16'

// -----

module {
  func.func @i8_bias(%ctx: !hip.context,
                     %query: memref<1x4x16xf16, 1>,
                     %key: memref<1x4x16xf16, 1>,
                     %value: memref<1x4x16xf16, 1>,
                     %bias: memref<48xi8, 1>,
                     %output: memref<1x4x16xf16, 1>) {
    hip.multi_head_attention(%ctx)
        ins(%query, %key, %value, %bias :
            memref<1x4x16xf16, 1>, memref<1x4x16xf16, 1>,
            memref<1x4x16xf16, 1>, memref<48xi8, 1>)
        outs(%output : memref<1x4x16xf16, 1>)
        {num_heads = 2 : i64,
         mask_filter_value = -1.000000e+04 : f32,
         scale = 5.000000e-01 : f32,
         unidirectional = 0 : i64}
    return
  }
}

// CHECK: 'hip.multi_head_attention' op bias has element type 'i8' but the query has 'f16'

// -----

module {
  func.func @f32_query(%ctx: !hip.context,
                       %query: memref<1x4x16xf32, 1>,
                       %key: memref<1x4x16xf32, 1>,
                       %value: memref<1x4x16xf32, 1>,
                       %output: memref<1x4x16xf32, 1>) {
    hip.multi_head_attention(%ctx)
        ins(%query, %key, %value :
            memref<1x4x16xf32, 1>, memref<1x4x16xf32, 1>,
            memref<1x4x16xf32, 1>)
        outs(%output : memref<1x4x16xf32, 1>)
        {num_heads = 2 : i64,
         mask_filter_value = -1.000000e+04 : f32,
         scale = 5.000000e-01 : f32,
         unidirectional = 0 : i64}
    return
  }
}

// CHECK: 'hip.multi_head_attention' op only f16 is supported by the runtime kernel, query has element type 'f32'
