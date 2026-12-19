// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --verify-diagnostics

func.func @partial_block(%ctx: !hip.context, %a: memref<1x33xf16>,
                         %b: memref<1x18xi8>, %y: memref<1x1xf32>) {
  // expected-error @+1 {{K to contain whole blocks}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<1x33xf16>, memref<1x18xi8>)
    outs(%y : memref<1x1xf32>) {K = 33 : i64, N = 1 : i64, encoding = "q4_0",
    encoding_version = 1 : i64, group_size = 32 : i64}
  return
}

// -----

func.func @wrong_encoding_block(%ctx: !hip.context, %a: memref<1x256xf16>,
                                %b: memref<65x144xi8>, %y: memref<1x65xf32>) {
  // q4_K has the same row byte count as q4_0 here, but a different block size.
  // expected-error @+1 {{requires group_size to match the encoding block}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<1x256xf16>, memref<65x144xi8>)
    outs(%y : memref<1x65xf32>) {K = 256 : i64, N = 65 : i64, encoding = "q4_K",
    encoding_version = 1 : i64, group_size = 32 : i64}
  return
}

// -----

func.func @wrong_bytes(%ctx: !hip.context, %a: memref<?x256xf32>,
                       %b: memref<65x66xui8>, %y: memref<?x65xf32>) {
  // expected-error @+1 {{packed row byte count must be 98}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<?x256xf32>, memref<65x66xui8>)
    outs(%y : memref<?x65xf32>) {K = 256 : i64, N = 65 : i64, encoding = "iq3_xxs",
    encoding_version = 1 : i64, group_size = 256 : i64}
  return
}

// -----

func.func @row_overflow(%ctx: !hip.context, %a: memref<?x9223372036854775776xf16>,
                        %b: memref<1x34xui8>, %y: memref<?x1xf16>) {
  // expected-error @+1 {{packed row byte count overflows i64}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<?x9223372036854775776xf16>, memref<1x34xui8>)
    outs(%y : memref<?x1xf16>) {K = 9223372036854775776 : i64, N = 1 : i64,
    encoding = "q8_0", encoding_version = 1 : i64, group_size = 32 : i64}
  return
}

// -----

func.func @dense_encoding(%ctx: !hip.context, %a: memref<1x32xf16>,
                          %b: memref<1x64xi8>, %y: memref<1x1xf32>) {
  // expected-error @+1 {{unknown block encoding: f16}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<1x32xf16>, memref<1x64xi8>)
    outs(%y : memref<1x1xf32>) {K = 32 : i64, N = 1 : i64, encoding = "f16",
    encoding_version = 1 : i64, group_size = 1 : i64}
  return
}

// -----

func.func @mismatched_rows(%ctx: !hip.context, %a: memref<2x32xf16>,
                           %b: memref<1x18xi8>, %y: memref<1x1xf32>) {
  // expected-error @+1 {{output[M,N]}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<2x32xf16>, memref<1x18xi8>)
    outs(%y : memref<1x1xf32>) {K = 32 : i64, N = 1 : i64, encoding = "q4_0",
    encoding_version = 1 : i64, group_size = 32 : i64}
  return
}

// -----

func.func @overlap(%ctx: !hip.context, %a: memref<1x32xf16>, %b: memref<32x18xi8>) {
  // expected-error @+1 {{destination must not alias an input}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<1x32xf16>, memref<32x18xi8>)
    outs(%a : memref<1x32xf16>) {K = 32 : i64, N = 32 : i64, encoding = "q4_0",
    encoding_version = 1 : i64, group_size = 32 : i64}
  return
}

// -----

func.func @mixed_domains(%ctx: !hip.context, %a: tensor<1x32xf16>,
                         %b: memref<1x18xi8>, %y: tensor<1x1xf32>) -> tensor<1x1xf32> {
  // expected-error @+1 {{requires all tensor or all memref data operands}}
  %r = hip.matmul_packed(%ctx) ins(%a, %b : tensor<1x32xf16>, memref<1x18xi8>)
    outs(%y : tensor<1x1xf32>) {K = 32 : i64, N = 1 : i64, encoding = "q4_0",
    encoding_version = 1 : i64, group_size = 32 : i64} : tensor<1x1xf32>
  return %r : tensor<1x1xf32>
}

// -----

func.func @unknown_version(%ctx: !hip.context, %a: memref<1x32xf16>,
                           %b: memref<1x18xi8>, %y: memref<1x1xf32>) {
  // expected-error @+1 {{requires encoding_version = 1}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<1x32xf16>, memref<1x18xi8>)
    outs(%y : memref<1x1xf32>) {K = 32 : i64, N = 1 : i64, encoding = "q4_0",
    encoding_version = 2 : i64, group_size = 32 : i64}
  return
}

// -----

func.func @integer_output(%ctx: !hip.context, %a: memref<1x32xf16>,
                          %b: memref<1x18xi8>, %y: memref<1x1xi32>) {
  // expected-error @+1 {{requires f16 or f32 activation and output storage}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<1x32xf16>, memref<1x18xi8>)
    outs(%y : memref<1x1xi32>) {K = 32 : i64, N = 1 : i64, encoding = "q4_0",
    encoding_version = 1 : i64, group_size = 32 : i64}
  return
}

// -----

func.func @zero_rows(%ctx: !hip.context, %a: memref<0x32xf16>,
                     %b: memref<1x18xi8>, %y: memref<0x1xf16>) {
  // expected-error @+1 {{requires positive M}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<0x32xf16>, memref<1x18xi8>)
    outs(%y : memref<0x1xf16>) {K = 32 : i64, N = 1 : i64, encoding = "q4_0",
    encoding_version = 1 : i64, group_size = 32 : i64}
  return
}

// -----

func.func @zero_destination_rows(%ctx: !hip.context, %a: memref<?x32xf16>,
                                 %b: memref<1x18xi8>, %y: memref<0x1xf16>) {
  // expected-error @+1 {{requires positive M}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<?x32xf16>, memref<1x18xi8>)
    outs(%y : memref<0x1xf16>) {K = 32 : i64, N = 1 : i64, encoding = "q4_0",
    encoding_version = 1 : i64, group_size = 32 : i64}
  return
}

// -----

func.func @weight_overflow(%ctx: !hip.context, %a: memref<?x32xf16>,
                           %b: memref<512409557603043101x18xui8>,
                           %y: memref<?x512409557603043101xf16>) {
  // A single q4_0 row fits; the full weight buffer does not.
  // expected-error @+1 {{packed weight byte count overflows i64}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<?x32xf16>, memref<512409557603043101x18xui8>)
    outs(%y : memref<?x512409557603043101xf16>) {K = 32 : i64, N = 512409557603043101 : i64,
    encoding = "q4_0", encoding_version = 1 : i64, group_size = 32 : i64}
  return
}

// -----

func.func @unknown_arithmetic(%ctx: !hip.context, %a: memref<1x32xf16>,
                              %b: memref<1x18xi8>, %y: memref<1x1xf16>) {
  // expected-error @+4 {{expected ::mlir::hip::Arithmetic to be one of: exact, f16_operands_f32_accumulate, f16_operands_f32_accumulate_reassoc}}
  // expected-error @+3 {{failed to parse Hip_ArithmeticAttr parameter 'value'}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<1x32xf16>, memref<1x18xi8>)
    outs(%y : memref<1x1xf16>) {K = 32 : i64, N = 1 : i64, encoding = "q4_0",
    encoding_version = 1 : i64, group_size = 32 : i64, arithmetic = #hip.arithmetic<fast>}
  return
}
