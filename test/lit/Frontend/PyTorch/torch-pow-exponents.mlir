// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The constant exponents for which a tensor power has a cheaper or a more exact
// form than hip.pow, and the element types of a power.

// The mean square of an RMS norm: x ** 2 is one product.
// CHECK-LABEL: func.func @square(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<2x3xf32>, %[[H:[a-z0-9]+]]: tensor<2x3xf16>, %[[B:[a-z0-9]+]]: tensor<2x3xbf16>)
// CHECK-NOT: hip.cast
// CHECK: hip.mul({{.*}}) ins(%[[X]], %[[X]] : tensor<2x3xf32>, tensor<2x3xf32>)
// CHECK: hip.mul({{.*}}) ins(%[[H]], %[[H]] : tensor<2x3xf16>, tensor<2x3xf16>)
// CHECK: hip.mul({{.*}}) ins(%[[B]], %[[B]] : tensor<2x3xbf16>, tensor<2x3xbf16>)
// CHECK-NOT: hip.
// CHECK-NOT: torch.
func.func @square(%x: !torch.vtensor<[2,3],f32>, %h: !torch.vtensor<[2,3],f16>, %b: !torch.vtensor<[2,3],bf16>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],bf16>) {
  %int2 = torch.constant.int 2
  %0 = torch.aten.pow.Tensor_Scalar %x, %int2 : !torch.vtensor<[2,3],f32>, !torch.int -> !torch.vtensor<[2,3],f32>
  %1 = torch.aten.pow.Tensor_Scalar %h, %int2 : !torch.vtensor<[2,3],f16>, !torch.int -> !torch.vtensor<[2,3],f16>
  %2 = torch.aten.pow.Tensor_Scalar %b, %int2 : !torch.vtensor<[2,3],bf16>, !torch.int -> !torch.vtensor<[2,3],bf16>
  return %0, %1, %2 : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],bf16>
}

// -----

// Past four axes the product runs over one packed axis.
// CHECK-LABEL: func.func @square_rank_5(
// CHECK: %[[P:.*]] = tensor.collapse_shape %{{.*}} : tensor<2x2x2x2x3xf32> into tensor<48xf32>
// CHECK: %[[S:.*]] = hip.mul({{.*}}) ins(%[[P]], %[[P]] : tensor<48xf32>, tensor<48xf32>)
// CHECK: tensor.expand_shape %[[S]] {{.*}} into tensor<2x2x2x2x3xf32>
func.func @square_rank_5(%x: !torch.vtensor<[2,2,2,2,3],f32>) -> !torch.vtensor<[2,2,2,2,3],f32> {
  %int2 = torch.constant.int 2
  %0 = torch.aten.pow.Tensor_Scalar %x, %int2 : !torch.vtensor<[2,2,2,2,3],f32>, !torch.int -> !torch.vtensor<[2,2,2,2,3],f32>
  return %0 : !torch.vtensor<[2,2,2,2,3],f32>
}

// -----

// PyTorch computes a Python exponent of 0.5 with sqrt, which gives NaN for -inf
// and -0 for -0 where pow gives inf and 0. An FP16 rsqrt rounds once.
// CHECK-LABEL: func.func @square_roots(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<4xf32>, %[[H:[a-z0-9]+]]: tensor<4xf16>)
// CHECK: hip.sqrt({{.*}}) ins(%[[X]] : tensor<4xf32>)
// CHECK: %[[R:.*]] = hip.sqrt({{.*}}) ins(%[[X]] : tensor<4xf32>)
// CHECK: hip.reciprocal({{.*}}) ins(%[[R]] : tensor<4xf32>)
// CHECK: hip.sqrt({{.*}}) ins(%[[H]] : tensor<4xf16>)
// CHECK: %[[W:.*]] = hip.cast({{.*}}) ins(%[[H]] : tensor<4xf16>) outs({{.*}} : tensor<4xf32>)
// CHECK: %[[S:.*]] = hip.sqrt({{.*}}) ins(%[[W]] : tensor<4xf32>)
// CHECK: %[[I:.*]] = hip.reciprocal({{.*}}) ins(%[[S]] : tensor<4xf32>)
// CHECK: hip.cast({{.*}}) ins(%[[I]] : tensor<4xf32>) outs({{.*}} : tensor<4xf16>)
// CHECK-NOT: hip.pow
func.func @square_roots(%x: !torch.vtensor<[4],f32>, %h: !torch.vtensor<[4],f16>) -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f16>, !torch.vtensor<[4],f16>) {
  %half = torch.constant.float 5.000000e-01
  %minus_half = torch.constant.float -5.000000e-01
  %0 = torch.aten.pow.Tensor_Scalar %x, %half : !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[4],f32>
  %1 = torch.aten.pow.Tensor_Scalar %x, %minus_half : !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[4],f32>
  %2 = torch.aten.pow.Tensor_Scalar %h, %half : !torch.vtensor<[4],f16>, !torch.float -> !torch.vtensor<[4],f16>
  %3 = torch.aten.pow.Tensor_Scalar %h, %minus_half : !torch.vtensor<[4],f16>, !torch.float -> !torch.vtensor<[4],f16>
  return %0, %1, %2, %3 : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f16>, !torch.vtensor<[4],f16>
}

// -----

// A tensor exponent of 0.5 is a pow in PyTorch, not a sqrt.
// CHECK-LABEL: func.func @tensor_exponent_half(
// CHECK: hip.pow({{.*}}) {exponent = 5.000000e-01 : f64}
// CHECK-NOT: hip.sqrt
func.func @tensor_exponent_half(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %e = torch.vtensor.literal(dense<5.000000e-01> : tensor<f32>) : !torch.vtensor<[],f32>
  %0 = torch.aten.pow.Tensor_Tensor %x, %e : !torch.vtensor<[4],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @reciprocal(
// CHECK: hip.reciprocal({{.*}} : tensor<4xf16>)
// CHECK-NOT: hip.pow
func.func @reciprocal(%x: !torch.vtensor<[4],f16>) -> !torch.vtensor<[4],f16> {
  %int-1 = torch.constant.int -1
  %0 = torch.aten.pow.Tensor_Scalar %x, %int-1 : !torch.vtensor<[4],f16>, !torch.int -> !torch.vtensor<[4],f16>
  return %0 : !torch.vtensor<[4],f16>
}

// -----

// PyTorch rounds the exponent to the type of the tensor: 2.3 is 2.30078125 in
// FP16 and 2.296875 in BF16.
// CHECK-LABEL: func.func @rounded_exponent(
// CHECK: hip.pow({{.*}} : tensor<4xf16>) {exponent = 2.300781{{[0-9]*}}{{(e\+00)?}} : f64}
// CHECK: hip.pow({{.*}} : tensor<4xbf16>) {exponent = 2.296875{{0*}}{{(e\+00)?}} : f64}
func.func @rounded_exponent(%h: !torch.vtensor<[4],f16>, %b: !torch.vtensor<[4],bf16>) -> (!torch.vtensor<[4],f16>, !torch.vtensor<[4],bf16>) {
  %float = torch.constant.float 2.300000e+00
  %0 = torch.aten.pow.Tensor_Scalar %h, %float : !torch.vtensor<[4],f16>, !torch.float -> !torch.vtensor<[4],f16>
  %1 = torch.aten.pow.Tensor_Scalar %b, %float : !torch.vtensor<[4],bf16>, !torch.float -> !torch.vtensor<[4],bf16>
  return %0, %1 : !torch.vtensor<[4],f16>, !torch.vtensor<[4],bf16>
}

// -----

// x ** torch.tensor(3): the exponent may have any type, also for FP16.
// CHECK-LABEL: func.func @exponents_of_other_types(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<2x3xf32>, %[[H:[a-z0-9]+]]: tensor<2x3xf16>)
// CHECK: hip.pow({{.*}}) ins(%[[X]] : tensor<2x3xf32>) outs({{.*}}) {exponent = 3.000000e+00 : f64}
// CHECK: hip.pow({{.*}}) ins(%[[X]] : tensor<2x3xf32>) outs({{.*}}) {exponent = 2.500000e+00 : f64}
// CHECK: hip.pow({{.*}}) ins(%[[H]] : tensor<2x3xf16>) outs({{.*}}) {exponent = 3.000000e+00 : f64}
// CHECK: hip.pow({{.*}}) ins(%[[H]] : tensor<2x3xf16>) outs({{.*}}) {exponent = 2.500000e+00 : f64}
// CHECK-NOT: torch.
func.func @exponents_of_other_types(%x: !torch.vtensor<[2,3],f32>, %h: !torch.vtensor<[2,3],f16>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],f16>) {
  %i64 = torch.vtensor.literal(dense<3> : tensor<si64>) : !torch.vtensor<[],si64>
  %f64 = torch.vtensor.literal(dense<2.500000e+00> : tensor<f64>) : !torch.vtensor<[],f64>
  %i32 = torch.vtensor.literal(dense<3> : tensor<3xsi32>) : !torch.vtensor<[3],si32>
  %f16 = torch.vtensor.literal(dense<2.500000e+00> : tensor<f16>) : !torch.vtensor<[],f16>
  %0 = torch.aten.pow.Tensor_Tensor %x, %i64 : !torch.vtensor<[2,3],f32>, !torch.vtensor<[],si64> -> !torch.vtensor<[2,3],f32>
  %1 = torch.aten.pow.Tensor_Tensor %x, %f64 : !torch.vtensor<[2,3],f32>, !torch.vtensor<[],f64> -> !torch.vtensor<[2,3],f32>
  %2 = torch.aten.pow.Tensor_Tensor %h, %i32 : !torch.vtensor<[2,3],f16>, !torch.vtensor<[3],si32> -> !torch.vtensor<[2,3],f16>
  %3 = torch.aten.pow.Tensor_Tensor %h, %f16 : !torch.vtensor<[2,3],f16>, !torch.vtensor<[],f16> -> !torch.vtensor<[2,3],f16>
  return %0, %1, %2, %3 : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],f16>
}

// -----

// An infinite exponent reaches the kernel as it is.
// CHECK-LABEL: func.func @infinite_exponent(
// CHECK: hip.pow({{.*}}) {exponent = 0x7FF0000000000000 : f64}
func.func @infinite_exponent(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %inf = torch.constant.float 0x7FF0000000000000
  %0 = torch.aten.pow.Tensor_Scalar %x, %inf : !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// Integers stay exact: x ** 5 is x * (x^2)^2. x ** 2.5 is computed in FP32.
// CHECK-LABEL: func.func @integer_base(
// CHECK-SAME: %[[N:[a-z0-9]+]]: tensor<4xi64>)
// CHECK: %[[N2:.*]] = hip.mul({{.*}}) ins(%[[N]], %[[N]] : tensor<4xi64>, tensor<4xi64>)
// CHECK: %[[N4:.*]] = hip.mul({{.*}}) ins(%[[N2]], %[[N2]] :
// CHECK: hip.mul({{.*}}) ins(%[[N]], %[[N4]] :
// CHECK: hip.constant {value = dense<1> : tensor<4xi64>}
// CHECK: %[[F:.*]] = hip.cast({{.*}}) ins(%[[N]] : tensor<4xi64>) outs({{.*}} : tensor<4xf32>)
// CHECK: hip.pow({{.*}}) ins(%[[F]] : tensor<4xf32>)
// CHECK-NOT: torch.
func.func @integer_base(%n: !torch.vtensor<[4],si64>) -> (!torch.vtensor<[4],si64>, !torch.vtensor<[4],si64>, !torch.vtensor<[4],f32>) {
  %int5 = torch.constant.int 5
  %int0 = torch.constant.int 0
  %float = torch.constant.float 2.500000e+00
  %0 = torch.aten.pow.Tensor_Scalar %n, %int5 : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[4],si64>
  %1 = torch.aten.pow.Tensor_Scalar %n, %int0 : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[4],si64>
  %2 = torch.aten.pow.Tensor_Scalar %n, %float : !torch.vtensor<[4],si64>, !torch.float -> !torch.vtensor<[4],f32>
  return %0, %1, %2 : !torch.vtensor<[4],si64>, !torch.vtensor<[4],si64>, !torch.vtensor<[4],f32>
}

// -----

// A Boolean base gives INT64.
// CHECK-LABEL: func.func @bool_base(
// CHECK: %[[N:.*]] = hip.cast({{.*}} : tensor<4xi1>) outs({{.*}} : tensor<4xi64>)
// CHECK: hip.mul({{.*}}) ins(%[[N]], %[[N]] :
func.func @bool_base(%b: !torch.vtensor<[4],i1>) -> !torch.vtensor<[4],si64> {
  %int2 = torch.constant.int 2
  %0 = torch.aten.pow.Tensor_Scalar %b, %int2 : !torch.vtensor<[4],i1>, !torch.int -> !torch.vtensor<[4],si64>
  return %0 : !torch.vtensor<[4],si64>
}

// -----

// FP16 exponents are raised in FP32. Their results are far from the FP32 limit,
// so no square is needed. 0.7 is 0.7001953125 in FP16, half its logarithm is
// not used.
// CHECK-LABEL: func.func @half_exponents(
// CHECK-SAME: %[[E:[a-z0-9]+]]: tensor<4xf16>)
// CHECK: %[[W:.*]] = hip.cast({{.*}}) ins(%[[E]] : tensor<4xf16>) outs({{.*}} : tensor<4xf32>)
// CHECK: %[[LN:.*]] = hip.constant {value = dense<-0.356395{{[0-9]*}}> : tensor<f32>}
// CHECK: %[[P:.*]] = hip.mul({{.*}}) ins(%[[W]], %[[LN]] :
// CHECK: %[[R:.*]] = hip.exp({{.*}}) ins(%[[P]] :
// CHECK-NOT: hip.mul
// CHECK: hip.cast({{.*}}) ins(%[[R]] : tensor<4xf32>) outs({{.*}} : tensor<4xf16>)
func.func @half_exponents(%e: !torch.vtensor<[4],f16>) -> !torch.vtensor<[4],f16> {
  %float = torch.constant.float 0.7
  %0 = torch.aten.pow.Scalar %float, %e : !torch.float, !torch.vtensor<[4],f16> -> !torch.vtensor<[4],f16>
  return %0 : !torch.vtensor<[4],f16>
}

// -----

// FP64 stays FP64, for the base and for the exponents.
// CHECK-LABEL: func.func @double_precision(
// CHECK-NOT: hip.cast
// CHECK: hip.pow({{.*}} : tensor<4xf64>) {exponent = 2.500000e+00 : f64}
// CHECK: hip.constant {value = dense<-0.178337471{{[0-9]*}}> : tensor<f64>}
// CHECK: hip.exp({{.*}} : tensor<4xf64>)
// CHECK-NOT: hip.cast
func.func @double_precision(%x: !torch.vtensor<[4],f64>) -> (!torch.vtensor<[4],f64>, !torch.vtensor<[4],f64>) {
  %exponent = torch.constant.float 2.500000e+00
  %base = torch.constant.float 0.7
  %0 = torch.aten.pow.Tensor_Scalar %x, %exponent : !torch.vtensor<[4],f64>, !torch.float -> !torch.vtensor<[4],f64>
  %1 = torch.aten.pow.Scalar %base, %x : !torch.float, !torch.vtensor<[4],f64> -> !torch.vtensor<[4],f64>
  return %0, %1 : !torch.vtensor<[4],f64>, !torch.vtensor<[4],f64>
}

// -----

// Run-time sizes. A base of one is x ** 0, which is one for NaN too.
// CHECK-LABEL: func.func @run_time_sizes(
// CHECK: hip.exp({{.*}} : tensor<?x3xf32>)
// CHECK: hip.pow({{.*}} : tensor<?x3xf32>) {exponent = 0.000000e+00 : f64}
// CHECK: hip.pow({{.*}} : tensor<?x3xf32>) {exponent = 3.000000e+00 : f64}
// CHECK-NOT: torch.
func.func @run_time_sizes(%x: !torch.vtensor<[?,3],f32>) -> (!torch.vtensor<[?,3],f32>, !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,3],f32>) {
  %float = torch.constant.float 0.7
  %one = torch.constant.int 1
  %e = torch.vtensor.literal(dense<3> : tensor<si64>) : !torch.vtensor<[],si64>
  %0 = torch.aten.pow.Scalar %float, %x : !torch.float, !torch.vtensor<[?,3],f32> -> !torch.vtensor<[?,3],f32>
  %1 = torch.aten.pow.Scalar %one, %x : !torch.int, !torch.vtensor<[?,3],f32> -> !torch.vtensor<[?,3],f32>
  %2 = torch.aten.pow.Tensor_Tensor %x, %e : !torch.vtensor<[?,3],f32>, !torch.vtensor<[],si64> -> !torch.vtensor<[?,3],f32>
  return %0, %1, %2 : !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,3],f32>
}
