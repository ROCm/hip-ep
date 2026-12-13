// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip=conv-integer-quant-conv | FileCheck %s

// hip.quant_conv is outlined only from @main_graph's entry block. The same
// static ConvInteger in any other function stays on hip.conv.
module {
  // A uint8 1x1 convolution of x=2, w=3 with both zero points omitted is
  // (2-0)*(3-0)=6. Rebasing each operand by 128 gives (-126)*(-125)=15750
  // unless the omitted zero points are materialized as 0, which rebase to
  // -128 and restore the product through the correction convolutions.
  func.func @main_graph(
      %x: tensor<1x1x2x2xi8>, %w: tensor<1x1x1x1xi8>,
      %xu: tensor<1x1x2x2xui8>, %wu: tensor<1x1x1x1xui8>,
      %xd: tensor<?x1x2x2xi8>, %xzp: tensor<i8>,
      %x1: tensor<1x1x4xi8>, %w1: tensor<2x1x2xi8>, %wz1: tensor<2x1x1xi8>,
      %xm: tensor<1x1x2x2xui8>, %wm: tensor<1x1x1x1xi8>,
      %xs: tensor<1x1x2x2xsi8>, %ws: tensor<1x1x1x1xsi8>,
      %xc: tensor<1x1x1x1xi8>) -> (
        tensor<1x1x2x2xi32>, tensor<1x1x2x2xi32>, tensor<?x1x2x2xi32>,
        tensor<1x1x2x2xi32>, tensor<1x2x3xi32>, tensor<1x1x2x2xi32>,
        tensor<1x1x2x2xsi32>, tensor<1x1x2x2xi32>, tensor<1x1x1x1xi32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %signed = "onnx.ConvInteger"(%x, %w) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x2x2xi8>, tensor<1x1x1x1xi8>) -> tensor<1x1x2x2xi32>
    %omitted = "onnx.ConvInteger"(%xu, %wu) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x2x2xui8>, tensor<1x1x1x1xui8>) -> tensor<1x1x2x2xi32>
    %dynamic = "onnx.ConvInteger"(%xd, %w) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<?x1x2x2xi8>, tensor<1x1x1x1xi8>) -> tensor<?x1x2x2xi32>
    %with_zp = "onnx.ConvInteger"(%x, %w, %xzp) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x2x2xi8>, tensor<1x1x1x1xi8>, tensor<i8>)
        -> tensor<1x1x2x2xi32>
    %rank3_zp = "onnx.ConvInteger"(%x1, %w1, %none, %wz1) {
      kernel_shape = [2], strides = [1], dilations = [1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x4xi8>, tensor<2x1x2xi8>, none, tensor<2x1x1xi8>)
        -> tensor<1x2x3xi32>
    %mixed = "onnx.ConvInteger"(%xm, %wm) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x2x2xui8>, tensor<1x1x1x1xi8>) -> tensor<1x1x2x2xi32>
    %signed_i32 = "onnx.ConvInteger"(%x, %w) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x2x2xi8>, tensor<1x1x1x1xi8>) -> tensor<1x1x2x2xsi32>
    %signed_i8 = "onnx.ConvInteger"(%xs, %ws) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x2x2xsi8>, tensor<1x1x1x1xsi8>) -> tensor<1x1x2x2xi32>
    // H: (1 + 2 - 1) / 3 + 1 = 1 output row, and its window is all padding.
    %pad_only = "onnx.ConvInteger"(%xc, %w) {
      kernel_shape = [1, 1], strides = [3, 1], dilations = [1, 1],
      pads = [2, 0, 0, 0], group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x1x1xi8>, tensor<1x1x1x1xi8>) -> tensor<1x1x1x1xi32>
    return %signed, %omitted, %dynamic, %with_zp, %rank3_zp, %mixed,
           %signed_i32, %signed_i8, %pad_only :
        tensor<1x1x2x2xi32>, tensor<1x1x2x2xi32>, tensor<?x1x2x2xi32>,
        tensor<1x1x2x2xi32>, tensor<1x2x3xi32>, tensor<1x1x2x2xi32>,
        tensor<1x1x2x2xsi32>, tensor<1x1x2x2xi32>, tensor<1x1x1x1xi32>
  }

  // CHECK-LABEL: func.func @main_graph
  // Signed, no zero point: one convolution and no rebase cast.
  // CHECK-NOT: hip.cast
  // CHECK: hip.quant_conv
  // CHECK-SAME: tensor<1x1x2x2xi8>
  // CHECK-SAME: tensor<1x1x1x1xi8>
  // CHECK-NOT: hip.quant_conv

  // Both uint8 zero points omitted: materialized 0 and rebased by 128 to
  // -128. The weight is a function argument, so conv(x_zp, w) stays a
  // convolution, next to conv(x, w) and conv(x, w_zp). The product of the two
  // constant zero points, (-128) * (-128) * 1 = 16384, is folded into one
  // constant instead of a fourth convolution.
  // CHECK: hip.constant {{.*}}dense<0>
  // CHECK: hip.constant {{.*}}dense<128>
  // CHECK: hip.constant {{.*}}dense<-128> : tensor<1x1x1x1xi8>
  // CHECK: hip.quant_conv
  // CHECK: hip.quant_conv
  // CHECK: hip.quant_conv
  // CHECK: hip.constant {{.*}}dense<16384> : tensor<1x1x2x2xi32>
  // CHECK: hip.add
  // CHECK-NOT: hip.quant_conv

  // A dynamic batch cannot be outlined.
  // CHECK: = hip.conv
  // CHECK: tensor<?x1x2x2xf32>
  // CHECK-NOT: quant_conv

  // A non-constant zero point needs conv(x, w) - conv(x_zp, w).
  // CHECK: hip.quant_conv
  // CHECK: hip.quant_conv
  // CHECK: hip.sub

  // The rank-3 weight zero point is expanded with the weight, not reshaped
  // down to a scalar.
  // CHECK: tensor.expand_shape {{.*}} : tensor<2x1x1xi8> into tensor<2x1x1x1xi8>
  // CHECK-NOT: tensor.reshape {{.*}}tensor<2x1x1xi8>

  // Only the unsigned operand of a mixed pair gets a materialized zero point,
  // so there are two convolutions and no third. The uint8 input reaches
  // hip.quant_conv uncast, since the op rebases it.
  // CHECK: hip.constant {value = dense<0> : tensor<ui8>}
  // CHECK-NOT: hip.cast
  // CHECK: hip.quant_conv{{.*}}tensor<1x1x2x2xui8>, tensor<1x1x1x1xi8>
  // CHECK: hip.quant_conv
  // CHECK: hip.sub
  // CHECK-NOT: hip.quant_conv

  // hip.quant_conv only accepts a signless i32 result. An si32 ConvInteger
  // stays on hip.conv and is cast back.
  // CHECK: = hip.conv
  // CHECK: tensor<1x1x2x2xsi32>
  // CHECK-NOT: hip.quant_conv

  // si8 operands stay on hip.conv: retyping them to i8 would need a
  // tensor.bitcast that rocMLIR cannot bufferize.
  // CHECK-NOT: tensor.bitcast
  // CHECK: hip.cast{{.*}}tensor<1x1x2x2xsi8>
  // CHECK-NOT: hip.quant_conv
  // CHECK: = hip.conv

  // A window that reads only padding stays on hip.conv: the TOSA lowering
  // would have to crop the whole input.
  // CHECK-NOT: hip.quant_conv
  // CHECK: hip.cast{{.*}}tensor<1x1x1x1xi8>
  // CHECK-NOT: hip.quant_conv
  // CHECK: = hip.conv
  // CHECK-NOT: hip.quant_conv
  // CHECK-LABEL: func.func @conv_integer_not_in_main

  func.func @conv_integer_not_in_main(
      %x: tensor<1x1x2x2xi8>, %w: tensor<1x1x1x1xi8>) -> tensor<1x1x2x2xi32> {
    %y = "onnx.ConvInteger"(%x, %w) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x2x2xi8>, tensor<1x1x1x1xi8>) -> tensor<1x1x2x2xi32>
    return %y : tensor<1x1x2x2xi32>
  }

  // CHECK: = hip.conv
  // CHECK-NOT: quant_conv
}
