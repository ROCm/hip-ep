// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Torch ScalarType codes (15 bf16, 5 f16, 6 f32, 3 i32, 4 i64, 11 bool) are
// translated to ONNX element-type codes in hip.cast's `to` attribute
// (16 bf16, 10 f16, 1 f32, 6 i32, 7 i64, 9 bool). Both aten.to.dtype and
// prims.convert_element_type lower to the same hip.cast.

// CHECK-NOT: torch.
// CHECK-LABEL: func.func @bf16_casts
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xf32>) outs(%{{.*}} : tensor<4xbf16>) {to = 16 : i64} : tensor<4xbf16>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xbf16>) outs(%{{.*}} : tensor<4xf16>) {to = 10 : i64} : tensor<4xf16>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xf16>) outs(%{{.*}} : tensor<4xbf16>) {to = 16 : i64} : tensor<4xbf16>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xbf16>) outs(%{{.*}} : tensor<4xf32>) {to = 1 : i64} : tensor<4xf32>
// CHECK: return %{{.*}} : tensor<4xf32>

// CHECK-LABEL: func.func @int_casts
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi64>) outs(%{{.*}} : tensor<4xi32>) {to = 6 : i64} : tensor<4xi32>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi32>) outs(%{{.*}} : tensor<4xi64>) {to = 7 : i64} : tensor<4xi64>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi64>) outs(%{{.*}} : tensor<4xi32>) {to = 6 : i64} : tensor<4xi32>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi32>) outs(%{{.*}} : tensor<4xf32>) {to = 1 : i64} : tensor<4xf32>

// CHECK-LABEL: func.func @half_to_int_and_bool
// All three casts read the function argument directly.
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xf16>) outs(%{{.*}} : tensor<4xi32>) {to = 6 : i64} : tensor<4xi32>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xf16>) outs(%{{.*}} : tensor<4xi64>) {to = 7 : i64} : tensor<4xi64>
// float -> bool is a plain hip.cast with to = 9; the runtime kernel computes
// `x != 0`, matching PyTorch (NaN and 0.25 are true, -0.0 is false).
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xf16>) outs(%{{.*}} : tensor<4xi1>) {to = 9 : i64} : tensor<4xi1>
// CHECK: return %{{.*}}, %{{.*}}, %{{.*}} : tensor<4xi32>, tensor<4xi64>, tensor<4xi1>

// CHECK-LABEL: func.func @bfloat_to_bool
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xbf16>) outs(%{{.*}} : tensor<4xi1>) {to = 9 : i64} : tensor<4xi1>

// CHECK-LABEL: func.func @float_to_long
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xf32>) outs(%{{.*}} : tensor<4xi64>) {to = 7 : i64} : tensor<4xi64>

// Boolean casts are plain hip.cast through both ops, in both directions.
// CHECK-LABEL: func.func @to_bool
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xf32>) outs(%{{.*}} : tensor<4xi1>) {to = 9 : i64} : tensor<4xi1>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi64>) outs(%{{.*}} : tensor<4xi1>) {to = 9 : i64} : tensor<4xi1>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi32>) outs(%{{.*}} : tensor<4xi1>) {to = 9 : i64} : tensor<4xi1>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xf32>) outs(%{{.*}} : tensor<4xi1>) {to = 9 : i64} : tensor<4xi1>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi64>) outs(%{{.*}} : tensor<4xi1>) {to = 9 : i64} : tensor<4xi1>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi32>) outs(%{{.*}} : tensor<4xi1>) {to = 9 : i64} : tensor<4xi1>
// CHECK-NOT: hip.equal
// CHECK-NOT: hip.not

// CHECK-LABEL: func.func @from_bool
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi1>) outs(%{{.*}} : tensor<4xf16>) {to = 10 : i64} : tensor<4xf16>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi1>) outs(%{{.*}} : tensor<4xi64>) {to = 7 : i64} : tensor<4xi64>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi1>) outs(%{{.*}} : tensor<4xf32>) {to = 1 : i64} : tensor<4xf32>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi1>) outs(%{{.*}} : tensor<4xf16>) {to = 10 : i64} : tensor<4xf16>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi1>) outs(%{{.*}} : tensor<4xi64>) {to = 7 : i64} : tensor<4xi64>
// CHECK-NOT: hip.where

// CHECK-LABEL: func.func @bool_identity
// CHECK-NOT: hip.cast
// CHECK: return %{{.*}}, %{{.*}} : tensor<4xi1>, tensor<4xi1>

// CHECK-LABEL: func.func @int_float_pairs
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi32>) outs(%{{.*}} : tensor<4xf16>) {to = 10 : i64} : tensor<4xf16>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi64>) outs(%{{.*}} : tensor<4xbf16>) {to = 16 : i64} : tensor<4xbf16>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xbf16>) outs(%{{.*}} : tensor<4xi32>) {to = 6 : i64} : tensor<4xi32>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xbf16>) outs(%{{.*}} : tensor<4xi64>) {to = 7 : i64} : tensor<4xi64>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi64>) outs(%{{.*}} : tensor<4xf16>) {to = 10 : i64} : tensor<4xf16>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xi32>) outs(%{{.*}} : tensor<4xbf16>) {to = 16 : i64} : tensor<4xbf16>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xbf16>) outs(%{{.*}} : tensor<4xi32>) {to = 6 : i64} : tensor<4xi32>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<4xbf16>) outs(%{{.*}} : tensor<4xi64>) {to = 7 : i64} : tensor<4xi64>

// CHECK-NOT: torch.

module {
  func.func @bf16_casts(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %bf16 = torch.constant.int 15
    %half = torch.constant.int 5
    %float = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %a = torch.aten.to.dtype %x, %bf16, %false, %false, %none : !torch.vtensor<[4],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],bf16>
    %b = torch.prims.convert_element_type %a, %half : !torch.vtensor<[4],bf16>, !torch.int -> !torch.vtensor<[4],f16>
    %c = torch.aten.to.dtype %b, %bf16, %false, %false, %none : !torch.vtensor<[4],f16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],bf16>
    %out = torch.prims.convert_element_type %c, %float : !torch.vtensor<[4],bf16>, !torch.int -> !torch.vtensor<[4],f32>
    return %out : !torch.vtensor<[4],f32>
  }

  func.func @int_casts(%x: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],f32> {
    %int = torch.constant.int 3
    %long = torch.constant.int 4
    %float = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %a = torch.aten.to.dtype %x, %int, %false, %false, %none : !torch.vtensor<[4],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],si32>
    %b = torch.prims.convert_element_type %a, %long : !torch.vtensor<[4],si32>, !torch.int -> !torch.vtensor<[4],si64>
    %c = torch.prims.convert_element_type %b, %int : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[4],si32>
    %out = torch.aten.to.dtype %c, %float, %false, %false, %none : !torch.vtensor<[4],si32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],f32>
    return %out : !torch.vtensor<[4],f32>
  }
  func.func @half_to_int_and_bool(%x: !torch.vtensor<[4],f16>) -> (!torch.vtensor<[4],si32>, !torch.vtensor<[4],si64>, !torch.vtensor<[4],i1>) {
    %int = torch.constant.int 3
    %long = torch.constant.int 4
    %bool = torch.constant.int 11
    %false = torch.constant.bool false
    %none = torch.constant.none
    %a = torch.aten.to.dtype %x, %int, %false, %false, %none : !torch.vtensor<[4],f16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],si32>
    %b = torch.prims.convert_element_type %x, %long : !torch.vtensor<[4],f16>, !torch.int -> !torch.vtensor<[4],si64>
    %c = torch.aten.to.dtype %x, %bool, %false, %false, %none : !torch.vtensor<[4],f16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],i1>
    return %a, %b, %c : !torch.vtensor<[4],si32>, !torch.vtensor<[4],si64>, !torch.vtensor<[4],i1>
  }

  func.func @bfloat_to_bool(%x: !torch.vtensor<[4],bf16>) -> !torch.vtensor<[4],i1> {
    %bool = torch.constant.int 11
    %out = torch.prims.convert_element_type %x, %bool : !torch.vtensor<[4],bf16>, !torch.int -> !torch.vtensor<[4],i1>
    return %out : !torch.vtensor<[4],i1>
  }

  func.func @float_to_long(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],si64> {
    %long = torch.constant.int 4
    %false = torch.constant.bool false
    %none = torch.constant.none
    %out = torch.aten.to.dtype %x, %long, %false, %false, %none : !torch.vtensor<[4],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],si64>
    return %out : !torch.vtensor<[4],si64>
  }

  func.func @to_bool(%f: !torch.vtensor<[4],f32>, %l: !torch.vtensor<[4],si64>, %i: !torch.vtensor<[4],si32>) -> (!torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>) {
    %bool = torch.constant.int 11
    %false = torch.constant.bool false
    %none = torch.constant.none
    %a = torch.aten.to.dtype %f, %bool, %false, %false, %none : !torch.vtensor<[4],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],i1>
    %b = torch.aten.to.dtype %l, %bool, %false, %false, %none : !torch.vtensor<[4],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],i1>
    %c = torch.aten.to.dtype %i, %bool, %false, %false, %none : !torch.vtensor<[4],si32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],i1>
    %d = torch.prims.convert_element_type %f, %bool : !torch.vtensor<[4],f32>, !torch.int -> !torch.vtensor<[4],i1>
    %e = torch.prims.convert_element_type %l, %bool : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[4],i1>
    %g = torch.prims.convert_element_type %i, %bool : !torch.vtensor<[4],si32>, !torch.int -> !torch.vtensor<[4],i1>
    return %a, %b, %c, %d, %e, %g : !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>
  }

  func.func @from_bool(%x: !torch.vtensor<[4],i1>) -> (!torch.vtensor<[4],f16>, !torch.vtensor<[4],si64>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f16>, !torch.vtensor<[4],si64>) {
    %half = torch.constant.int 5
    %long = torch.constant.int 4
    %float = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %a = torch.aten.to.dtype %x, %half, %false, %false, %none : !torch.vtensor<[4],i1>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],f16>
    %b = torch.aten.to.dtype %x, %long, %false, %false, %none : !torch.vtensor<[4],i1>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],si64>
    %c = torch.aten.to.dtype %x, %float, %false, %false, %none : !torch.vtensor<[4],i1>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],f32>
    %d = torch.prims.convert_element_type %x, %half : !torch.vtensor<[4],i1>, !torch.int -> !torch.vtensor<[4],f16>
    %e = torch.prims.convert_element_type %x, %long : !torch.vtensor<[4],i1>, !torch.int -> !torch.vtensor<[4],si64>
    return %a, %b, %c, %d, %e : !torch.vtensor<[4],f16>, !torch.vtensor<[4],si64>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f16>, !torch.vtensor<[4],si64>
  }

  func.func @bool_identity(%x: !torch.vtensor<[4],i1>) -> (!torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>) {
    %bool = torch.constant.int 11
    %false = torch.constant.bool false
    %none = torch.constant.none
    %a = torch.aten.to.dtype %x, %bool, %false, %false, %none : !torch.vtensor<[4],i1>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],i1>
    %b = torch.prims.convert_element_type %x, %bool : !torch.vtensor<[4],i1>, !torch.int -> !torch.vtensor<[4],i1>
    return %a, %b : !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1>
  }

  func.func @int_float_pairs(%i: !torch.vtensor<[4],si32>, %l: !torch.vtensor<[4],si64>, %b: !torch.vtensor<[4],bf16>) -> (!torch.vtensor<[4],f16>, !torch.vtensor<[4],bf16>, !torch.vtensor<[4],si32>, !torch.vtensor<[4],si64>, !torch.vtensor<[4],f16>, !torch.vtensor<[4],bf16>, !torch.vtensor<[4],si32>, !torch.vtensor<[4],si64>) {
    %half = torch.constant.int 5
    %bf16 = torch.constant.int 15
    %int = torch.constant.int 3
    %long = torch.constant.int 4
    %false = torch.constant.bool false
    %none = torch.constant.none
    %a = torch.aten.to.dtype %i, %half, %false, %false, %none : !torch.vtensor<[4],si32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],f16>
    %c = torch.aten.to.dtype %l, %bf16, %false, %false, %none : !torch.vtensor<[4],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],bf16>
    %d = torch.aten.to.dtype %b, %int, %false, %false, %none : !torch.vtensor<[4],bf16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],si32>
    %e = torch.aten.to.dtype %b, %long, %false, %false, %none : !torch.vtensor<[4],bf16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],si64>
    %f = torch.prims.convert_element_type %l, %half : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[4],f16>
    %g = torch.prims.convert_element_type %i, %bf16 : !torch.vtensor<[4],si32>, !torch.int -> !torch.vtensor<[4],bf16>
    %h = torch.prims.convert_element_type %b, %int : !torch.vtensor<[4],bf16>, !torch.int -> !torch.vtensor<[4],si32>
    %k = torch.prims.convert_element_type %b, %long : !torch.vtensor<[4],bf16>, !torch.int -> !torch.vtensor<[4],si64>
    return %a, %c, %d, %e, %f, %g, %h, %k : !torch.vtensor<[4],f16>, !torch.vtensor<[4],bf16>, !torch.vtensor<[4],si32>, !torch.vtensor<[4],si64>, !torch.vtensor<[4],f16>, !torch.vtensor<[4],bf16>, !torch.vtensor<[4],si32>, !torch.vtensor<[4],si64>
  }
}
