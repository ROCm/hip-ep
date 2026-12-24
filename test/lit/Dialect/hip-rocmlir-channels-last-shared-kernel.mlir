// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-rocmlir-channels-last only changes the signature of a kernel one
// dispatch calls: a kernel that two dispatches share keeps its layout, whether
// it produces the tensor or reads it. The kernel use counts are taken once per
// module; this pins that they still count every dispatch.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-channels-last="min-spatial=16 accel-types=f16" %s \
// RUN:   | FileCheck %s

// One producer, one reader, each called once: the tensor is stored NHWC.

// CHECK-LABEL: func.func @a_producer(
// CHECK-SAME: -> tensor<1x4x8x16xf16>
// CHECK: hip.transpose({{.*}}) {{.*}}{perm = [0, 2, 3, 1]}
// CHECK-LABEL: func.func @a_reader(
// CHECK-SAME: tensor<1x4x8x16xf16>
// CHECK: hip.transpose({{.*}}) {{.*}}{perm = [0, 3, 1, 2]}
// CHECK-LABEL: func.func @main_graph(

func.func @a_producer(%x: tensor<1x8x4x8xf16>, %w: tensor<16x8x3x3xf16>,
                      %b: tensor<16xf16>) -> tensor<1x16x4x8xf16>
    attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<1x16x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x8xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c : tensor<1x16x4x8xf16>
}

func.func @a_reader(%x: tensor<1x16x4x8xf16>, %w: tensor<16x16x3x3xf16>,
                    %b: tensor<16xf16>) -> tensor<1x16x4x8xf16>
    attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<1x16x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x16x4x8xf16>,
                                       tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c : tensor<1x16x4x8xf16>
}

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x4x8xf16> {
  %o0 = tensor.empty() : tensor<1x16x4x8xf16>
  %k0 = hip.rocmlir(%ctx) @a_producer ins(%in, %w0, %b0 :
      tensor<1x8x4x8xf16>, tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%o0 : tensor<1x16x4x8xf16>) : tensor<1x16x4x8xf16>
  %o1 = tensor.empty() : tensor<1x16x4x8xf16>
  %k1 = hip.rocmlir(%ctx) @a_reader ins(%k0, %w1, %b1 :
      tensor<1x16x4x8xf16>, tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%o1 : tensor<1x16x4x8xf16>) : tensor<1x16x4x8xf16>
  return %k1 : tensor<1x16x4x8xf16>
}

// -----

// Two dispatches share the reader kernel: nothing changes.

// CHECK-LABEL: func.func @b_producer(
// CHECK-NOT: hip.transpose
// CHECK-LABEL: func.func @main_graph(
// CHECK-NOT: hip.transpose
// CHECK: return

func.func @b_producer(%x: tensor<1x8x4x8xf16>, %w: tensor<16x8x3x3xf16>,
                      %b: tensor<16xf16>) -> tensor<1x16x4x8xf16>
    attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<1x16x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x8xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c : tensor<1x16x4x8xf16>
}

func.func @b_reader(%x: tensor<1x16x4x8xf16>, %w: tensor<16x16x3x3xf16>,
                    %b: tensor<16xf16>) -> tensor<1x16x4x8xf16>
    attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<1x16x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x16x4x8xf16>,
                                       tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c : tensor<1x16x4x8xf16>
}

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>,
                      %w2: tensor<16x16x3x3xf16>, %b2: tensor<16xf16>)
    -> (tensor<1x16x4x8xf16>, tensor<1x16x4x8xf16>) {
  %o0 = tensor.empty() : tensor<1x16x4x8xf16>
  %k0 = hip.rocmlir(%ctx) @b_producer ins(%in, %w0, %b0 :
      tensor<1x8x4x8xf16>, tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%o0 : tensor<1x16x4x8xf16>) : tensor<1x16x4x8xf16>
  %o1 = tensor.empty() : tensor<1x16x4x8xf16>
  %k1 = hip.rocmlir(%ctx) @b_reader ins(%k0, %w1, %b1 :
      tensor<1x16x4x8xf16>, tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%o1 : tensor<1x16x4x8xf16>) : tensor<1x16x4x8xf16>
  %o2 = tensor.empty() : tensor<1x16x4x8xf16>
  %k2 = hip.rocmlir(%ctx) @b_reader ins(%k0, %w2, %b2 :
      tensor<1x16x4x8xf16>, tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%o2 : tensor<1x16x4x8xf16>) : tensor<1x16x4x8xf16>
  return %k1, %k2 : tensor<1x16x4x8xf16>, tensor<1x16x4x8xf16>
}

// -----

// Two dispatches share the producer kernel, each read by its own kernel:
// nothing changes.

// CHECK-LABEL: func.func @c_producer(
// CHECK-NOT: hip.transpose
// CHECK-LABEL: func.func @main_graph(
// CHECK-NOT: hip.transpose
// CHECK: return

func.func @c_producer(%x: tensor<1x8x4x8xf16>, %w: tensor<16x8x3x3xf16>,
                      %b: tensor<16xf16>) -> tensor<1x16x4x8xf16>
    attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<1x16x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x8xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c : tensor<1x16x4x8xf16>
}

func.func @c_reader0(%x: tensor<1x16x4x8xf16>, %w: tensor<16x16x3x3xf16>,
                     %b: tensor<16xf16>) -> tensor<1x16x4x8xf16>
    attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<1x16x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x16x4x8xf16>,
                                       tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c : tensor<1x16x4x8xf16>
}

func.func @c_reader1(%x: tensor<1x16x4x8xf16>, %w: tensor<16x16x3x3xf16>,
                     %b: tensor<16xf16>) -> tensor<1x16x4x8xf16>
    attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<1x16x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x16x4x8xf16>,
                                       tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c : tensor<1x16x4x8xf16>
}

func.func @main_graph(%ctx: !hip.context, %in0: tensor<1x8x4x8xf16>,
                      %in1: tensor<1x8x4x8xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> (tensor<1x16x4x8xf16>, tensor<1x16x4x8xf16>) {
  %o0 = tensor.empty() : tensor<1x16x4x8xf16>
  %k0 = hip.rocmlir(%ctx) @c_producer ins(%in0, %w0, %b0 :
      tensor<1x8x4x8xf16>, tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%o0 : tensor<1x16x4x8xf16>) : tensor<1x16x4x8xf16>
  %o1 = tensor.empty() : tensor<1x16x4x8xf16>
  %k1 = hip.rocmlir(%ctx) @c_producer ins(%in1, %w0, %b0 :
      tensor<1x8x4x8xf16>, tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%o1 : tensor<1x16x4x8xf16>) : tensor<1x16x4x8xf16>
  %o2 = tensor.empty() : tensor<1x16x4x8xf16>
  %k2 = hip.rocmlir(%ctx) @c_reader0 ins(%k0, %w1, %b1 :
      tensor<1x16x4x8xf16>, tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%o2 : tensor<1x16x4x8xf16>) : tensor<1x16x4x8xf16>
  %o3 = tensor.empty() : tensor<1x16x4x8xf16>
  %k3 = hip.rocmlir(%ctx) @c_reader1 ins(%k1, %w1, %b1 :
      tensor<1x16x4x8xf16>, tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%o3 : tensor<1x16x4x8xf16>) : tensor<1x16x4x8xf16>
  return %k2, %k3 : tensor<1x16x4x8xf16>, tensor<1x16x4x8xf16>
}
