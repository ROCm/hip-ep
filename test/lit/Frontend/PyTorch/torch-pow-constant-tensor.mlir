// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A power with a constant tensor for a base or an exponent. torch.export keeps
// the op that created the constant, so the number is read from the
// hip.constant it converts to.

// The ALiBi slopes of BLOOM with 16 heads (bloom-560m), as exported.
// CHECK-LABEL: func.func @bloom_slopes_16_heads
// CHECK: %[[E:.*]] = hip.range
// CHECK: %[[F:.*]] = hip.cast(%{{.*}}) ins(%[[E]] : tensor<16xi32>) outs({{.*}} : tensor<16xf32>)
// CHECK: %[[LN:.*]] = hip.constant {value = dense<-0.17328{{[0-9]*}}> : tensor<f32>}
// CHECK: %[[P:.*]] = hip.mul(%{{.*}}) ins(%[[F]], %[[LN]] : tensor<16xf32>, tensor<f32>)
// CHECK: %[[R:.*]] = hip.exp(%{{.*}}) ins(%[[P]] : tensor<16xf32>)
// CHECK: hip.mul(%{{.*}}) ins(%[[R]], %[[R]] : tensor<16xf32>, tensor<16xf32>)
// CHECK-NOT: torch.
func.func @bloom_slopes_16_heads() -> !torch.vtensor<[16],f32> {
  %0 = torch.prim.ListConstruct  : () -> !torch.list<int>
  %float = torch.constant.float 0.70710678118654757
  %int6 = torch.constant.int 6
  %none = torch.constant.none
  %cuda = torch.constant.device "cuda:0"
  %false = torch.constant.bool false
  %1 = torch.aten.full %0, %float, %int6, %none, %cuda, %false : !torch.list<int>, !torch.float, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[],f32>
  %int1 = torch.constant.int 1
  %int17 = torch.constant.int 17
  %int3 = torch.constant.int 3
  %2 = torch.aten.arange.start %int1, %int17, %int3, %none, %cuda, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[16],si32>
  %3 = torch.aten.pow.Tensor_Tensor %1, %2 : !torch.vtensor<[],f32>, !torch.vtensor<[16],si32> -> !torch.vtensor<[16],f32>
  return %3 : !torch.vtensor<[16],f32>
}

// -----

// BLOOM with 12 heads: the first eight slopes have a base of 0.5, a power of
// two, which needs no square.
// CHECK-LABEL: func.func @bloom_slopes_12_heads
// CHECK: hip.constant {value = dense<-0.69314{{[0-9]*}}> : tensor<f32>}
// CHECK: hip.mul
// CHECK: %[[R:.*]] = hip.exp
// CHECK-NOT: hip.mul
// CHECK: return %[[R]]
func.func @bloom_slopes_12_heads(%e: !torch.vtensor<[8],si32>) -> !torch.vtensor<[8],f32> {
  %0 = torch.prim.ListConstruct  : () -> !torch.list<int>
  %float = torch.constant.float 5.000000e-01
  %int6 = torch.constant.int 6
  %none = torch.constant.none
  %cuda = torch.constant.device "cuda:0"
  %false = torch.constant.bool false
  %1 = torch.aten.full %0, %float, %int6, %none, %cuda, %false : !torch.list<int>, !torch.float, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[],f32>
  %2 = torch.aten.pow.Tensor_Tensor %1, %e : !torch.vtensor<[],f32>, !torch.vtensor<[8],si32> -> !torch.vtensor<[8],f32>
  return %2 : !torch.vtensor<[8],f32>
}

// -----

// torch.tensor(0.7) is exported as a clone of a literal.
// CHECK-LABEL: func.func @base_clone_of_literal
// CHECK: hip.exp
// CHECK-NOT: torch.
func.func @base_clone_of_literal(%e: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %none = torch.constant.none
  %0 = torch.vtensor.literal(dense<0.699999988> : tensor<f32>) : !torch.vtensor<[],f32>
  %1 = torch.aten.clone %0, %none : !torch.vtensor<[],f32>, !torch.none -> !torch.vtensor<[],f32>
  %2 = torch.aten.pow.Tensor_Tensor %1, %e : !torch.vtensor<[],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
  return %2 : !torch.vtensor<[4],f32>
}

// -----

// A base of more than one element that holds one number broadcasts.
// CHECK-LABEL: func.func @base_splat_broadcasts
// CHECK: hip.mul(%{{.*}}) ins({{.*}} : tensor<4x3xf32>, tensor<f32>)
// CHECK: hip.exp
// CHECK-NOT: torch.
func.func @base_splat_broadcasts(%e: !torch.vtensor<[4,3],f32>) -> !torch.vtensor<[4,3],f32> {
  %0 = torch.vtensor.literal(dense<0.699999988> : tensor<4x1xf32>) : !torch.vtensor<[4,1],f32>
  %1 = torch.aten.pow.Tensor_Tensor %0, %e : !torch.vtensor<[4,1],f32>, !torch.vtensor<[4,3],f32> -> !torch.vtensor<[4,3],f32>
  return %1 : !torch.vtensor<[4,3],f32>
}

// -----

// 0.7 ** torch.arange(8): a Python base and integer exponents.
// CHECK-LABEL: func.func @scalar_base_integer_exponents
// CHECK: hip.cast({{.*}}tensor<8xi64>{{.*}}tensor<8xf32>
// CHECK: hip.exp
// CHECK-NOT: torch.
func.func @scalar_base_integer_exponents(%e: !torch.vtensor<[8],si64>) -> !torch.vtensor<[8],f32> {
  %float = torch.constant.float 0.7
  %0 = torch.aten.pow.Scalar %float, %e : !torch.float, !torch.vtensor<[8],si64> -> !torch.vtensor<[8],f32>
  return %0 : !torch.vtensor<[8],f32>
}

// -----

// CHECK-LABEL: func.func @exponent_scalar_tensor
// CHECK: hip.pow{{.*}}2.500000e+00
// CHECK-NOT: torch.
func.func @exponent_scalar_tensor(%x: !torch.vtensor<[4,3],f32>) -> !torch.vtensor<[4,3],f32> {
  %float = torch.constant.float 2.500000e+00
  %int6 = torch.constant.int 6
  %none = torch.constant.none
  %cuda = torch.constant.device "cuda:0"
  %false = torch.constant.bool false
  %0 = torch.aten.scalar_tensor %float, %int6, %none, %cuda, %false : !torch.float, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[],f32>
  %1 = torch.aten.pow.Tensor_Tensor %x, %0 : !torch.vtensor<[4,3],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[4,3],f32>
  return %1 : !torch.vtensor<[4,3],f32>
}
