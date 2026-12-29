// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Past the requantize of a quantized conv, the rocMLIR fusion takes the graph
// of dequantizes, pointwise ops and quantizes that reads the conv, and a
// dequantize that only that graph reads. Inside the kernel, a quantized add
// or mul of two dequantizes becomes the integer form that ONNX Runtime's
// QLinearAdd and QLinearMul compute, with a unit-scale quantize. A value that
// a dequantize widened is never a kernel result.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor %s \
// RUN:   | FileCheck %s

// Hard swish, y * q(q(y + 3) / 6): one kernel and one u8 result.
// The add is a * 0.25 / 0.5 + (0 - 0.5 * 128 + 3 * 1 / 0.5) = a * 0.5 - 58.
// The mul is (y - 128) * t * (0.25 * 0.125 / 0.0625) + 10.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x2x4x4xui8>
// CHECK: %[[Y:.*]] = hip.quantize_linear
// CHECK: %[[YF:.*]] = hip.cast(%{{.*}}) ins(%[[Y]] : {{.*}}) {to = 1 : i64}
// CHECK: %[[A:.*]] = hip.mul(%{{.*}}) ins(%[[YF]], %{{.*}} :
// CHECK: %[[B:.*]] = hip.constant {value = dense<-5.800000e+01> : tensor<f32>}
// CHECK: %[[S:.*]] = hip.add(%{{.*}}) ins(%[[A]], %[[B]] :
// CHECK-DAG: %[[ONE:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<f32>}
// CHECK-DAG: %[[Z0:.*]] = hip.constant {value = dense<0> : tensor<ui8>}
// CHECK: %[[T:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[S]], %[[ONE]] : {{.*}}) zero_point(%[[Z0]] : tensor<ui8>)
// CHECK-DAG: hip.dequantize_linear(%{{.*}}) ins(%[[T]],
// CHECK-DAG: hip.reciprocal
// CHECK: %[[T2:.*]] = hip.quantize_linear
// CHECK: %[[T2F:.*]] = hip.cast(%{{.*}}) ins(%[[T2]] :
// CHECK: %[[YF2:.*]] = hip.cast(%{{.*}}) ins(%[[Y]] :
// CHECK: %[[ZA:.*]] = hip.constant {value = dense<1.280000e+02> : tensor<f32>}
// CHECK: %[[YC:.*]] = hip.sub(%{{.*}}) ins(%[[YF2]], %[[ZA]] :
// CHECK: %[[P:.*]] = hip.mul(%{{.*}}) ins(%[[YC]], %[[T2F]] :
// CHECK: %[[RATIO:.*]] = hip.constant {value = dense<5.000000e-01> : tensor<f32>}
// CHECK: %[[PS:.*]] = hip.mul(%{{.*}}) ins(%[[P]], %[[RATIO]] :
// CHECK: %[[ZC:.*]] = hip.constant {value = dense<1.000000e+01> : tensor<f32>}
// CHECK: %[[H:.*]] = hip.add(%{{.*}}) ins(%[[PS]], %[[ZC]] :
// CHECK: %[[OUT:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[H]],
// CHECK: return %[[OUT]] : tensor<1x2x4x4xui8>

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.dequantize_linear
// CHECK-NOT: hip.quantize_linear
// CHECK: hip.rocmlir
// CHECK-NOT: hip.dequantize_linear
// CHECK-NOT: hip.quantize_linear
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x4x4xui8>)
    -> tensor<1x2x4x4xui8> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %w = hip.constant {value = dense<1> : tensor<2x2x1x1xi8>} : tensor<2x2x1x1xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %ye = tensor.empty() : tensor<1x2x4x4xui8>
  %y = hip.qlinear_conv(%ctx) ins(%x, %xs, %xz, %w, %ws, %wz, %ys, %yz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%ye : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>

  %fe0 = tensor.empty() : tensor<1x2x4x4xf32>
  %d0 = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe0 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %three = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %z0 = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %ce = tensor.empty() : tensor<f32>
  %c = hip.dequantize_linear(%ctx) ins(%three, %one : tensor<ui8>, tensor<f32>)
         zero_point(%z0 : tensor<ui8>) outs(%ce : tensor<f32>)
         {axis = 1 : i64, block_size = 0 : i64} : tensor<f32>
  %ae = tensor.empty() : tensor<1x2x4x4xf32>
  %a = hip.add(%ctx) ins(%d0, %c : tensor<1x2x4x4xf32>, tensor<f32>)
         outs(%ae : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %ts = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %te = tensor.empty() : tensor<1x2x4x4xui8>
  %t = hip.quantize_linear(%ctx) ins(%a, %ts : tensor<1x2x4x4xf32>, tensor<f32>)
         zero_point(%z0 : tensor<ui8>) outs(%te : tensor<1x2x4x4xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x2x4x4xui8>

  %fe1 = tensor.empty() : tensor<1x2x4x4xf32>
  %d1 = hip.dequantize_linear(%ctx) ins(%t, %ts : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%z0 : tensor<ui8>) outs(%fe1 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %six = hip.constant {value = dense<6.0> : tensor<f32>} : tensor<f32>
  %re = tensor.empty() : tensor<f32>
  %r = hip.reciprocal(%ctx) ins(%six : tensor<f32>) outs(%re : tensor<f32>)
         : tensor<f32>
  %me = tensor.empty() : tensor<1x2x4x4xf32>
  %m = hip.mul(%ctx) ins(%d1, %r : tensor<1x2x4x4xf32>, tensor<f32>)
         outs(%me : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %t2s = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %t2e = tensor.empty() : tensor<1x2x4x4xui8>
  %t2 = hip.quantize_linear(%ctx) ins(%m, %t2s : tensor<1x2x4x4xf32>, tensor<f32>)
          zero_point(%z0 : tensor<ui8>) outs(%t2e : tensor<1x2x4x4xui8>)
          {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
           saturate = 1 : i64} : tensor<1x2x4x4xui8>

  %fe2 = tensor.empty() : tensor<1x2x4x4xf32>
  %d2 = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe2 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %fe3 = tensor.empty() : tensor<1x2x4x4xf32>
  %d3 = hip.dequantize_linear(%ctx) ins(%t2, %t2s : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%z0 : tensor<ui8>) outs(%fe3 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %he = tensor.empty() : tensor<1x2x4x4xf32>
  %h = hip.mul(%ctx) ins(%d2, %d3 : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
         outs(%he : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %zs = hip.constant {value = dense<0.0625> : tensor<f32>} : tensor<f32>
  %zz = hip.constant {value = dense<10> : tensor<ui8>} : tensor<ui8>
  %ze = tensor.empty() : tensor<1x2x4x4xui8>
  %z = hip.quantize_linear(%ctx) ins(%h, %zs : tensor<1x2x4x4xf32>, tensor<f32>)
         zero_point(%zz : tensor<ui8>) outs(%ze : tensor<1x2x4x4xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x2x4x4xui8>
  return %z : tensor<1x2x4x4xui8>
}

// -----

// Residual add: the dequantize of the other side is read only by the add, so
// it joins and the kernel reads the u8 residual. With rA = 0.25 / 0.5 and
// rB = 0.125 / 0.5, the sum is a * 0.5 + (r * 0.25 + (3 - (0.5 * 128 +
// 0.25 * 4))) = a * 0.5 + (r * 0.25 - 62).

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: %[[R:[^:]*]]: tensor<1x2x4x4xui8>) -> tensor<1x2x4x4xui8>
// CHECK: %[[Y:.*]] = hip.quantize_linear
// CHECK: %[[YF:.*]] = hip.cast(%{{.*}}) ins(%[[Y]] :
// CHECK: %[[A:.*]] = hip.mul(%{{.*}}) ins(%[[YF]], %{{.*}} :
// CHECK: %[[RF:.*]] = hip.cast(%{{.*}}) ins(%[[R]] :
// CHECK: %[[RS:.*]] = hip.mul(%{{.*}}) ins(%[[RF]], %{{.*}} :
// CHECK: %[[FIXED:.*]] = hip.constant {value = dense<-6.200000e+01> : tensor<f32>}
// CHECK: %[[BP:.*]] = hip.add(%{{.*}}) ins(%[[RS]], %[[FIXED]] :
// CHECK: %[[S:.*]] = hip.add(%{{.*}}) ins(%[[A]], %[[BP]] :
// CHECK: %[[OUT:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[S]],
// CHECK-NOT: hip.dequantize_linear
// CHECK: return %[[OUT]]

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.dequantize_linear
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x4x4xui8>,
                      %res: tensor<1x2x4x4xui8>) -> tensor<1x2x4x4xui8> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %w = hip.constant {value = dense<1> : tensor<2x2x1x1xi8>} : tensor<2x2x1x1xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %ye = tensor.empty() : tensor<1x2x4x4xui8>
  %y = hip.qlinear_conv(%ctx) ins(%x, %xs, %xz, %w, %ws, %wz, %ys, %yz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%ye : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  %fe0 = tensor.empty() : tensor<1x2x4x4xf32>
  %d0 = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe0 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %rs = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %rz = hip.constant {value = dense<4> : tensor<ui8>} : tensor<ui8>
  %fe1 = tensor.empty() : tensor<1x2x4x4xf32>
  %d1 = hip.dequantize_linear(%ctx) ins(%res, %rs : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%rz : tensor<ui8>) outs(%fe1 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %ae = tensor.empty() : tensor<1x2x4x4xf32>
  %a = hip.add(%ctx) ins(%d0, %d1 : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
         outs(%ae : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %os = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %oz = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %oe = tensor.empty() : tensor<1x2x4x4xui8>
  %o = hip.quantize_linear(%ctx) ins(%a, %os : tensor<1x2x4x4xf32>, tensor<f32>)
         zero_point(%oz : tensor<ui8>) outs(%oe : tensor<1x2x4x4xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x2x4x4xui8>
  return %o : tensor<1x2x4x4xui8>
}

// -----

// A dequantize whose f32 value leaves the graph stays outside: the kernel
// would otherwise write four bytes for each one it reads.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x2x4x4xui8>
// CHECK-NOT: hip.dequantize_linear
// CHECK: return

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[Y:.*]] = hip.rocmlir
// CHECK: hip.dequantize_linear(%{{.*}}) ins(%[[Y]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x4x4xui8>)
    -> tensor<1x2x4x4xf32> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %w = hip.constant {value = dense<1> : tensor<2x2x1x1xi8>} : tensor<2x2x1x1xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %ye = tensor.empty() : tensor<1x2x4x4xui8>
  %y = hip.qlinear_conv(%ctx) ins(%x, %xs, %xz, %w, %ws, %wz, %ys, %yz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%ye : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  %fe = tensor.empty() : tensor<1x2x4x4xf32>
  %d = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
         zero_point(%yz : tensor<ui8>) outs(%fe : tensor<1x2x4x4xf32>)
         {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  return %d : tensor<1x2x4x4xf32>
}

// -----

// Squeeze-and-excitation: the conv gives one value per channel, and the mul
// broadcasts it over the plane. That would make the kernel compute a larger
// output than its GEMM, so the mul and its dequantizes stay outside. The plane
// dequantize, the mul and the quantize become an elementwise kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.kernel, rock.nongemm}
// CHECK: hip.dequantize_linear
// CHECK: hip.mul
// CHECK: hip.quantize_linear

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x2x1x1xui8>
// CHECK-NOT: hip.dequantize_linear
// CHECK: return

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}}
// CHECK: hip.dequantize_linear
// CHECK: hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}}
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x1x1xui8>,
                      %plane: tensor<1x2x4x4xui8>) -> tensor<1x2x4x4xui8> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %w = hip.constant {value = dense<1> : tensor<2x2x1x1xi8>} : tensor<2x2x1x1xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %ye = tensor.empty() : tensor<1x2x1x1xui8>
  %y = hip.qlinear_conv(%ctx) ins(%x, %xs, %xz, %w, %ws, %wz, %ys, %yz :
         tensor<1x2x1x1xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%ye : tensor<1x2x1x1xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x1x1xui8>
  %fe0 = tensor.empty() : tensor<1x2x1x1xf32>
  %d0 = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x1x1xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe0 : tensor<1x2x1x1xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x1x1xf32>
  %fe1 = tensor.empty() : tensor<1x2x4x4xf32>
  %d1 = hip.dequantize_linear(%ctx) ins(%plane, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe1 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %me = tensor.empty() : tensor<1x2x4x4xf32>
  %m = hip.mul(%ctx) ins(%d1, %d0 : tensor<1x2x4x4xf32>, tensor<1x2x1x1xf32>)
         outs(%me : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %os = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %oe = tensor.empty() : tensor<1x2x4x4xui8>
  %o = hip.quantize_linear(%ctx) ins(%m, %os : tensor<1x2x4x4xf32>, tensor<f32>)
         zero_point(%yz : tensor<ui8>) outs(%oe : tensor<1x2x4x4xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x2x4x4xui8>
  return %o : tensor<1x2x4x4xui8>
}

// -----

// A zero output scale has no QLinearAdd form (its ratios divide by zero), so
// the add stays a float add of the two dequantizes.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-NOT: 0x7F800000
// CHECK: %[[DA:.*]] = hip.dequantize_linear
// CHECK-NOT: 0x7F800000
// CHECK: hip.add(%{{.*}}) ins(%[[DA]],
// CHECK-NOT: 0x7F800000
// CHECK-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x4x4xui8>,
                      %r: tensor<1x2x4x4xui8>) -> tensor<1x2x4x4xui8> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %w = hip.constant {value = dense<1> : tensor<2x2x1x1xi8>} : tensor<2x2x1x1xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %ye = tensor.empty() : tensor<1x2x4x4xui8>
  %y = hip.qlinear_conv(%ctx) ins(%x, %xs, %xz, %w, %ws, %wz, %ys, %yz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%ye : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  %fe0 = tensor.empty() : tensor<1x2x4x4xf32>
  %da = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe0 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %rs = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %rz = hip.constant {value = dense<4> : tensor<ui8>} : tensor<ui8>
  %fe1 = tensor.empty() : tensor<1x2x4x4xf32>
  %db = hip.dequantize_linear(%ctx) ins(%r, %rs : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%rz : tensor<ui8>) outs(%fe1 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %ae = tensor.empty() : tensor<1x2x4x4xf32>
  %a = hip.add(%ctx) ins(%da, %db : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
         outs(%ae : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %os = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %oz = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %oe = tensor.empty() : tensor<1x2x4x4xui8>
  %o = hip.quantize_linear(%ctx) ins(%a, %os : tensor<1x2x4x4xf32>, tensor<f32>)
         zero_point(%oz : tensor<ui8>) outs(%oe : tensor<1x2x4x4xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x2x4x4xui8>
  return %o : tensor<1x2x4x4xui8>
}

// -----

// A QLinear conv with a bias whose result has two readers: a residual add
// (QLinearAdd form) and the graph output. The plan passes its trial, and the
// decomposed chain keeps the same result value, readers and context, so the
// outline that follows also succeeds: the conv result leaves the kernel as a
// second result.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: hip.quant_conv
// CHECK: return {{.*}}, {{.*}} : tensor<1x2x4x4xui8>, tensor<1x2x4x4xui8>
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K:.*]]:2 = hip.rocmlir
// CHECK-NOT: hip.qlinear_conv
// CHECK: return %[[K]]#{{[01]}}, %[[K]]#{{[01]}}
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x4x4xui8>,
                      %r: tensor<1x2x4x4xui8>)
    -> (tensor<1x2x4x4xui8>, tensor<1x2x4x4xui8>) {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %w = hip.constant {value = dense<1> : tensor<2x2x1x1xi8>} : tensor<2x2x1x1xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %b = hip.constant {value = dense<[5, -7]> : tensor<2xi32>} : tensor<2xi32>
  %ye = tensor.empty() : tensor<1x2x4x4xui8>
  %y = hip.qlinear_conv(%ctx) ins(%x, %xs, %xz, %w, %ws, %wz, %ys, %yz, %b :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>, tensor<2xi32>)
         outs(%ye : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  %fe0 = tensor.empty() : tensor<1x2x4x4xf32>
  %da = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe0 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %rs = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %rz = hip.constant {value = dense<4> : tensor<ui8>} : tensor<ui8>
  %fe1 = tensor.empty() : tensor<1x2x4x4xf32>
  %db = hip.dequantize_linear(%ctx) ins(%r, %rs : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%rz : tensor<ui8>) outs(%fe1 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %ae = tensor.empty() : tensor<1x2x4x4xf32>
  %a = hip.add(%ctx) ins(%da, %db : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
         outs(%ae : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %os = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %oz = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %oe = tensor.empty() : tensor<1x2x4x4xui8>
  %o = hip.quantize_linear(%ctx) ins(%a, %os : tensor<1x2x4x4xf32>, tensor<f32>)
         zero_point(%oz : tensor<ui8>) outs(%oe : tensor<1x2x4x4xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x2x4x4xui8>
  return %o, %y : tensor<1x2x4x4xui8>, tensor<1x2x4x4xui8>
}

// -----

// Residual add whose skip side also feeds a conv: hip-rocmlir-prepare-quant
// retypes the skip to i8 with its zero point lowered by 128, while the conv
// result and the add result stay ui8. The add still takes the QLinearAdd form
// in ui8 codes: the kernel adds 128 back to the skip before scaling it, so
// the constants are those of the all-ui8 residual add above.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]*}}_dequantize_linear_add_quantize_linear_{{[0-9]+}}
// CHECK-SAME: (%[[S:[^:]*]]: tensor<1x2x4x4xi8>, {{.*}}) -> tensor<1x2x4x4xui8>
// CHECK: %[[Y:.*]] = hip.quantize_linear
// CHECK: %[[YF:.*]] = hip.cast(%{{.*}}) ins(%[[Y]] :
// CHECK: %[[A:.*]] = hip.mul(%{{.*}}) ins(%[[YF]], %{{.*}} :
// CHECK: %[[SF:.*]] = hip.cast(%{{.*}}) ins(%[[S]] : tensor<1x2x4x4xi8>)
// CHECK: %[[C128:.*]] = hip.constant {value = dense<1.280000e+02> : tensor<f32>}
// CHECK: %[[SU:.*]] = hip.add(%{{.*}}) ins(%[[SF]], %[[C128]] :
// CHECK: %[[SS:.*]] = hip.mul(%{{.*}}) ins(%[[SU]], %{{.*}} :
// CHECK: %[[FIXED:.*]] = hip.constant {value = dense<-6.200000e+01> : tensor<f32>}
// CHECK: %[[BP:.*]] = hip.add(%{{.*}}) ins(%[[SS]], %[[FIXED]] :
// CHECK: %[[SUM:.*]] = hip.add(%{{.*}}) ins(%[[A]], %[[BP]] :
// CHECK: %[[Z0:.*]] = hip.constant {value = dense<0> : tensor<ui8>}
// CHECK: %[[OUT:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[SUM]], %{{.*}}) zero_point(%[[Z0]] : tensor<ui8>)
// CHECK-NOT: hip.dequantize_linear
// CHECK: return %[[OUT]]

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.dequantize_linear
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x4x4xui8>)
    -> tensor<1x2x4x4xui8> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %w = hip.constant {value = dense<1> : tensor<2x2x1x1xi8>} : tensor<2x2x1x1xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ss = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %sz = hip.constant {value = dense<4> : tensor<ui8>} : tensor<ui8>
  %se = tensor.empty() : tensor<1x2x4x4xui8>
  %s = hip.qlinear_conv(%ctx) ins(%x, %xs, %xz, %w, %ws, %wz, %ss, %sz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%se : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %ye = tensor.empty() : tensor<1x2x4x4xui8>
  %y = hip.qlinear_conv(%ctx) ins(%s, %ss, %sz, %w, %ws, %wz, %ys, %yz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%ye : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  %fe0 = tensor.empty() : tensor<1x2x4x4xf32>
  %da = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe0 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %fe1 = tensor.empty() : tensor<1x2x4x4xf32>
  %db = hip.dequantize_linear(%ctx) ins(%s, %ss : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%sz : tensor<ui8>) outs(%fe1 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %ae = tensor.empty() : tensor<1x2x4x4xf32>
  %a = hip.add(%ctx) ins(%da, %db : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
         outs(%ae : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %os = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %oz = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %oe = tensor.empty() : tensor<1x2x4x4xui8>
  %o = hip.quantize_linear(%ctx) ins(%a, %os : tensor<1x2x4x4xf32>, tensor<f32>)
         zero_point(%oz : tensor<ui8>) outs(%oe : tensor<1x2x4x4xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x2x4x4xui8>
  return %o : tensor<1x2x4x4xui8>
}

// -----

// A mixed add the graph itself holds: %sk is i8 where it is written and the
// conv result is ui8, so nothing retyped either side. ORT reads an i8 operand
// in i8, and a ui8 QLinearAdd would round a sum that lands on a half one unit
// away from it, so the add keeps the float form.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: hip.dequantize_linear
// CHECK: hip.dequantize_linear
// CHECK: hip.add
// CHECK: hip.quantize_linear
// CHECK: return

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x4x4xui8>,
                      %sk: tensor<1x2x4x4xi8>) -> tensor<1x2x4x4xui8> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %w = hip.constant {value = dense<1> : tensor<2x2x1x1xi8>} : tensor<2x2x1x1xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %ye = tensor.empty() : tensor<1x2x4x4xui8>
  %y = hip.qlinear_conv(%ctx) ins(%x, %xs, %xz, %w, %ws, %wz, %ys, %yz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%ye : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  %fe0 = tensor.empty() : tensor<1x2x4x4xf32>
  %da = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe0 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %ss = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %sz = hip.constant {value = dense<-124> : tensor<i8>} : tensor<i8>
  %fe1 = tensor.empty() : tensor<1x2x4x4xf32>
  %db = hip.dequantize_linear(%ctx) ins(%sk, %ss : tensor<1x2x4x4xi8>, tensor<f32>)
          zero_point(%sz : tensor<i8>) outs(%fe1 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %ae = tensor.empty() : tensor<1x2x4x4xf32>
  %a = hip.add(%ctx) ins(%da, %db : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
         outs(%ae : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %os = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %oz = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %oe = tensor.empty() : tensor<1x2x4x4xui8>
  %o = hip.quantize_linear(%ctx) ins(%a, %os : tensor<1x2x4x4xf32>, tensor<f32>)
         zero_point(%oz : tensor<ui8>) outs(%oe : tensor<1x2x4x4xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x2x4x4xui8>
  return %o : tensor<1x2x4x4xui8>
}

// -----

// Mul whose one side the retyping turned into i8, the graph of the residual
// add above with a mul in place of the add. QLinearMul subtracts the zero
// point, and a - zA is the same integer in either type's codes, so the i8
// side keeps its stored zero point of -124 and only the product's constants
// follow: 0.25 * 0.125 / 0.5 = 0.0625, then the ui8 output zero point.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]*}}_dequantize_linear_mul_quantize_linear_{{[0-9]+}}
// CHECK-SAME: (%[[S:[^:]*]]: tensor<1x2x4x4xi8>, {{.*}}) -> tensor<1x2x4x4xui8>
// CHECK: %[[Y:.*]] = hip.quantize_linear
// CHECK: %[[SF:.*]] = hip.cast(%{{.*}}) ins(%[[S]] : tensor<1x2x4x4xi8>)
// CHECK: %[[ZS:.*]] = hip.constant {value = dense<-1.240000e+02> : tensor<f32>}
// CHECK: %[[SC:.*]] = hip.sub(%{{.*}}) ins(%[[SF]], %[[ZS]] :
// CHECK: %[[YF:.*]] = hip.cast(%{{.*}}) ins(%[[Y]] :
// CHECK: %[[ZY:.*]] = hip.constant {value = dense<1.280000e+02> : tensor<f32>}
// CHECK: %[[YC:.*]] = hip.sub(%{{.*}}) ins(%[[YF]], %[[ZY]] :
// CHECK: %[[P:.*]] = hip.mul(%{{.*}}) ins(%[[YC]], %[[SC]] :
// CHECK: %[[RATIO:.*]] = hip.constant {value = dense<6.250000e-02> : tensor<f32>}
// CHECK: %[[PS:.*]] = hip.mul(%{{.*}}) ins(%[[P]], %[[RATIO]] :
// CHECK: %[[ZC:.*]] = hip.constant {value = dense<3.000000e+00> : tensor<f32>}
// CHECK: %[[SUM:.*]] = hip.add(%{{.*}}) ins(%[[PS]], %[[ZC]] :
// CHECK: %[[Z0:.*]] = hip.constant {value = dense<0> : tensor<ui8>}
// CHECK: %[[OUT:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[SUM]], %{{.*}}) zero_point(%[[Z0]] : tensor<ui8>)
// CHECK-NOT: hip.dequantize_linear
// CHECK: return %[[OUT]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x4x4xui8>)
    -> tensor<1x2x4x4xui8> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %w = hip.constant {value = dense<1> : tensor<2x2x1x1xi8>} : tensor<2x2x1x1xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ss = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %sz = hip.constant {value = dense<4> : tensor<ui8>} : tensor<ui8>
  %se = tensor.empty() : tensor<1x2x4x4xui8>
  %s = hip.qlinear_conv(%ctx) ins(%x, %xs, %xz, %w, %ws, %wz, %ss, %sz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%se : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %ye = tensor.empty() : tensor<1x2x4x4xui8>
  %y = hip.qlinear_conv(%ctx) ins(%s, %ss, %sz, %w, %ws, %wz, %ys, %yz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%ye : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  %fe0 = tensor.empty() : tensor<1x2x4x4xf32>
  %da = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe0 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %fe1 = tensor.empty() : tensor<1x2x4x4xf32>
  %db = hip.dequantize_linear(%ctx) ins(%s, %ss : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%sz : tensor<ui8>) outs(%fe1 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %me = tensor.empty() : tensor<1x2x4x4xf32>
  %m = hip.mul(%ctx) ins(%da, %db : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
         outs(%me : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %os = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %oz = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %oe = tensor.empty() : tensor<1x2x4x4xui8>
  %o = hip.quantize_linear(%ctx) ins(%m, %os : tensor<1x2x4x4xf32>, tensor<f32>)
         zero_point(%oz : tensor<ui8>) outs(%oe : tensor<1x2x4x4xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x2x4x4xui8>
  return %o : tensor<1x2x4x4xui8>
}

// -----

// An add of two ui8 sides whose own result feeds a conv: the retyping turns
// the add's quantize into i8 with a zero point of 3 - 128. The add keeps the
// ui8 constants of the residual case above and the quantize, which rounds to
// i32 before it adds its zero point, stores the rounded ui8 code 128 lower.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]*}}_dequantize_linear_add_quantize_linear_{{[0-9]+}}
// CHECK-SAME: %[[R:[^:]*]]: tensor<1x2x4x4xui8>) -> tensor<1x2x4x4xi8>
// CHECK: %[[Y:.*]] = hip.quantize_linear
// CHECK: %[[YF:.*]] = hip.cast(%{{.*}}) ins(%[[Y]] :
// CHECK: %[[A:.*]] = hip.mul(%{{.*}}) ins(%[[YF]], %{{.*}} :
// CHECK: %[[RF:.*]] = hip.cast(%{{.*}}) ins(%[[R]] :
// CHECK: %[[RS:.*]] = hip.mul(%{{.*}}) ins(%[[RF]], %{{.*}} :
// CHECK: %[[FIXED:.*]] = hip.constant {value = dense<-6.200000e+01> : tensor<f32>}
// CHECK: %[[BP:.*]] = hip.add(%{{.*}}) ins(%[[RS]], %[[FIXED]] :
// CHECK: %[[SUM:.*]] = hip.add(%{{.*}}) ins(%[[A]], %[[BP]] :
// CHECK: %[[ZM:.*]] = hip.constant {value = dense<-128> : tensor<i8>}
// CHECK: %[[ONE:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<f32>}
// CHECK: %[[OUT:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[SUM]], %[[ONE]] : {{.*}}) zero_point(%[[ZM]] : tensor<i8>)
// CHECK: return %[[OUT]] : tensor<1x2x4x4xi8>
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x4x4xui8>,
                      %r: tensor<1x2x4x4xui8>) -> tensor<1x2x4x4xui8> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %w = hip.constant {value = dense<1> : tensor<2x2x1x1xi8>} : tensor<2x2x1x1xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %ye = tensor.empty() : tensor<1x2x4x4xui8>
  %y = hip.qlinear_conv(%ctx) ins(%x, %xs, %xz, %w, %ws, %wz, %ys, %yz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%ye : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  %fe0 = tensor.empty() : tensor<1x2x4x4xf32>
  %da = hip.dequantize_linear(%ctx) ins(%y, %ys : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%yz : tensor<ui8>) outs(%fe0 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %rs = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %rz = hip.constant {value = dense<4> : tensor<ui8>} : tensor<ui8>
  %fe1 = tensor.empty() : tensor<1x2x4x4xf32>
  %db = hip.dequantize_linear(%ctx) ins(%r, %rs : tensor<1x2x4x4xui8>, tensor<f32>)
          zero_point(%rz : tensor<ui8>) outs(%fe1 : tensor<1x2x4x4xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>
  %ae = tensor.empty() : tensor<1x2x4x4xf32>
  %a = hip.add(%ctx) ins(%da, %db : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
         outs(%ae : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %os = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %oz = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %oe = tensor.empty() : tensor<1x2x4x4xui8>
  %o = hip.quantize_linear(%ctx) ins(%a, %os : tensor<1x2x4x4xf32>, tensor<f32>)
         zero_point(%oz : tensor<ui8>) outs(%oe : tensor<1x2x4x4xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x2x4x4xui8>
  %zs = hip.constant {value = dense<0.0625> : tensor<f32>} : tensor<f32>
  %zz = hip.constant {value = dense<10> : tensor<ui8>} : tensor<ui8>
  %ze = tensor.empty() : tensor<1x2x4x4xui8>
  %z = hip.qlinear_conv(%ctx) ins(%o, %os, %oz, %w, %ws, %wz, %zs, %zz :
         tensor<1x2x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<2x2x1x1xi8>,
         tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>)
         outs(%ze : tensor<1x2x4x4xui8>)
         {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
          pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xui8>
  return %z : tensor<1x2x4x4xui8>
}
