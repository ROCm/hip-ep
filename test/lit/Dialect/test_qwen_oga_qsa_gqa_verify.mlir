// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt %s --split-input-file --verify-diagnostics
module {
  func.func @native(%ctx: !hip.context, %q: memref<1x?x6144xf16, 1>,
      %k: memref<1x?x1024xf16, 1>, %hidden: memref<1x?x5120xf16, 1>,
      %kv: memref<1x4x65536x256xf16, 1>, %len: memref<1xi32, 1>,
      %cap: memref<i32, 1>, %w: memref<640x5120xbf16, 1>,
      %n: memref<128xbf16, 1>, %rope: memref<262144x32xf32, 1>,
      %pos: memref<3x1x?xi64, 1>, %aux: memref<1x65536x128xbf16, 1>,
      %nativepast: memref<1xi32, 1>) {
    "hip.qwen_oga_qsa_gqa"(%ctx, %q, %k, %k, %kv, %kv, %len, %cap, %hidden, %w, %n, %n, %n,
        %rope, %rope, %pos, %aux, %nativepast, %q, %kv, %kv, %aux) :
      (!hip.context, memref<1x?x6144xf16, 1>, memref<1x?x1024xf16, 1>, memref<1x?x1024xf16, 1>,
       memref<1x4x65536x256xf16, 1>, memref<1x4x65536x256xf16, 1>, memref<1xi32, 1>, memref<i32, 1>,
       memref<1x?x5120xf16, 1>, memref<640x5120xbf16, 1>, memref<128xbf16, 1>, memref<128xbf16, 1>, memref<128xbf16, 1>,
       memref<262144x32xf32, 1>, memref<262144x32xf32, 1>, memref<3x1x?xi64, 1>, memref<1x65536x128xbf16, 1>, memref<1xi32, 1>, memref<1x?x6144xf16, 1>,
       memref<1x4x65536x256xf16, 1>, memref<1x4x65536x256xf16, 1>, memref<1x65536x128xbf16, 1>) -> ()
    return
  }
}

// -----
module {
  func.func @wrong_state_width(%ctx: !hip.context, %q: memref<1x?x6144xf16, 1>,
      %k: memref<1x?x1024xf16, 1>, %hidden: memref<1x?x5120xf16, 1>,
      %kv: memref<1x4x65536x256xf16, 1>, %len: memref<1xi32, 1>,
      %cap: memref<i32, 1>, %w: memref<640x5120xbf16, 1>,
      %n: memref<128xbf16, 1>, %rope: memref<262144x32xf32, 1>,
      %pos: memref<3x1x?xi64, 1>, %aux: memref<1x65536x127xbf16, 1>,
      %nativepast: memref<1xi32, 1>) {
    // expected-error@+1 {{matching BF16}}
    "hip.qwen_oga_qsa_gqa"(%ctx, %q, %k, %k, %kv, %kv, %len, %cap, %hidden, %w, %n, %n, %n,
        %rope, %rope, %pos, %aux, %nativepast, %q, %kv, %kv, %aux) :
      (!hip.context, memref<1x?x6144xf16, 1>, memref<1x?x1024xf16, 1>, memref<1x?x1024xf16, 1>,
       memref<1x4x65536x256xf16, 1>, memref<1x4x65536x256xf16, 1>, memref<1xi32, 1>, memref<i32, 1>,
       memref<1x?x5120xf16, 1>, memref<640x5120xbf16, 1>, memref<128xbf16, 1>, memref<128xbf16, 1>, memref<128xbf16, 1>,
       memref<262144x32xf32, 1>, memref<262144x32xf32, 1>, memref<3x1x?xi64, 1>, memref<1x65536x127xbf16, 1>, memref<1xi32, 1>, memref<1x?x6144xf16, 1>,
       memref<1x4x65536x256xf16, 1>, memref<1x4x65536x256xf16, 1>, memref<1x65536x127xbf16, 1>) -> ()
    return
  }
}

// -----
module {
  func.func @wrong_state_capacity(%ctx: !hip.context, %q: memref<1x?x6144xf16, 1>,
      %k: memref<1x?x1024xf16, 1>, %hidden: memref<1x?x5120xf16, 1>,
      %kv: memref<1x4x65536x256xf16, 1>, %len: memref<1xi32, 1>,
      %cap: memref<i32, 1>, %w: memref<640x5120xbf16, 1>,
      %n: memref<128xbf16, 1>, %rope: memref<262144x32xf32, 1>,
      %pos: memref<3x1x?xi64, 1>, %aux: memref<1x65532x128xbf16, 1>,
      %nativepast: memref<1xi32, 1>) {
    // expected-error@+1 {{batch/capacity}}
    "hip.qwen_oga_qsa_gqa"(%ctx, %q, %k, %k, %kv, %kv, %len, %cap, %hidden, %w, %n, %n, %n,
        %rope, %rope, %pos, %aux, %nativepast, %q, %kv, %kv, %aux) :
      (!hip.context, memref<1x?x6144xf16, 1>, memref<1x?x1024xf16, 1>, memref<1x?x1024xf16, 1>,
       memref<1x4x65536x256xf16, 1>, memref<1x4x65536x256xf16, 1>, memref<1xi32, 1>, memref<i32, 1>,
       memref<1x?x5120xf16, 1>, memref<640x5120xbf16, 1>, memref<128xbf16, 1>, memref<128xbf16, 1>, memref<128xbf16, 1>,
       memref<262144x32xf32, 1>, memref<262144x32xf32, 1>, memref<3x1x?xi64, 1>, memref<1x65532x128xbf16, 1>, memref<1xi32, 1>, memref<1x?x6144xf16, 1>,
       memref<1x4x65536x256xf16, 1>, memref<1x4x65536x256xf16, 1>, memref<1x65532x128xbf16, 1>) -> ()
    return
  }
}

// -----
module {
  func.func @wrong_length_type(%ctx: !hip.context, %q: memref<1x?x6144xf16, 1>,
      %k: memref<1x?x1024xf16, 1>, %hidden: memref<1x?x5120xf16, 1>,
      %kv: memref<1x4x65536x256xf16, 1>, %len: memref<1xi32, 1>,
      %cap: memref<i32, 1>, %w: memref<640x5120xbf16, 1>,
      %n: memref<128xbf16, 1>, %rope: memref<262144x32xf32, 1>,
      %pos: memref<3x1x?xi64, 1>, %aux: memref<1x65536x128xbf16, 1>,
      %nativepast: memref<1xi64, 1>) {
    // expected-error@+1 {{int32}}
    "hip.qwen_oga_qsa_gqa"(%ctx, %q, %k, %k, %kv, %kv, %len, %cap, %hidden, %w, %n, %n, %n,
        %rope, %rope, %pos, %aux, %nativepast, %q, %kv, %kv, %aux) :
      (!hip.context, memref<1x?x6144xf16, 1>, memref<1x?x1024xf16, 1>, memref<1x?x1024xf16, 1>,
       memref<1x4x65536x256xf16, 1>, memref<1x4x65536x256xf16, 1>, memref<1xi32, 1>, memref<i32, 1>,
       memref<1x?x5120xf16, 1>, memref<640x5120xbf16, 1>, memref<128xbf16, 1>, memref<128xbf16, 1>, memref<128xbf16, 1>,
       memref<262144x32xf32, 1>, memref<262144x32xf32, 1>, memref<3x1x?xi64, 1>, memref<1x65536x128xbf16, 1>, memref<1xi64, 1>, memref<1x?x6144xf16, 1>,
       memref<1x4x65536x256xf16, 1>, memref<1x4x65536x256xf16, 1>, memref<1x65536x128xbf16, 1>) -> ()
    return
  }
}

// -----
module {
  func.func @batch_two(%ctx: !hip.context, %q: memref<2x?x6144xf16, 1>,
      %k: memref<2x?x1024xf16, 1>, %hidden: memref<2x?x5120xf16, 1>,
      %kv: memref<2x4x65536x256xf16, 1>, %len: memref<2xi32, 1>,
      %cap: memref<i32, 1>, %w: memref<640x5120xbf16, 1>,
      %n: memref<128xbf16, 1>, %rope: memref<262144x32xf32, 1>,
      %pos: memref<3x2x?xi64, 1>, %aux: memref<2x65536x128xbf16, 1>,
      %nativepast: memref<2xi32, 1>) {
    // expected-error@+1 {{batch one}}
    "hip.qwen_oga_qsa_gqa"(%ctx, %q, %k, %k, %kv, %kv, %len, %cap, %hidden, %w, %n, %n, %n,
        %rope, %rope, %pos, %aux, %nativepast, %q, %kv, %kv, %aux) :
      (!hip.context, memref<2x?x6144xf16, 1>, memref<2x?x1024xf16, 1>, memref<2x?x1024xf16, 1>,
       memref<2x4x65536x256xf16, 1>, memref<2x4x65536x256xf16, 1>, memref<2xi32, 1>, memref<i32, 1>,
       memref<2x?x5120xf16, 1>, memref<640x5120xbf16, 1>, memref<128xbf16, 1>, memref<128xbf16, 1>, memref<128xbf16, 1>,
       memref<262144x32xf32, 1>, memref<262144x32xf32, 1>, memref<3x2x?xi64, 1>, memref<2x65536x128xbf16, 1>, memref<2xi32, 1>, memref<2x?x6144xf16, 1>,
       memref<2x4x65536x256xf16, 1>, memref<2x4x65536x256xf16, 1>, memref<2x65536x128xbf16, 1>) -> ()
    return
  }
}
