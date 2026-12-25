// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm --cse | FileCheck %s

// CHECK-LABEL: llvm.func @ncw_static
// CHECK-DAG: %[[ZERO:[a-zA-Z0-9_]+]] = llvm.mlir.constant(0 : i64)
// CHECK-DAG: %[[ONE:[a-zA-Z0-9_]+]] = llvm.mlir.constant(1 : i64)
// CHECK-DAG: %[[TWO:[a-zA-Z0-9_]+]] = llvm.mlir.constant(2 : i64)
// CHECK-DAG: %[[THREE:[a-zA-Z0-9_]+]] = llvm.mlir.constant(3 : i64)
// CHECK-DAG: %[[FOUR:[a-zA-Z0-9_]+]] = llvm.mlir.constant(4 : i64)
// CHECK-DAG: %[[FIVE:[a-zA-Z0-9_]+]] = llvm.mlir.constant(5 : i64)
// CHECK-DAG: %[[EIGHT:[a-zA-Z0-9_]+]] = llvm.mlir.constant(8 : i64)
// CHECK: llvm.call @wrap_conv_transpose({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[ONE]], %[[TWO]], %[[ONE]], %[[FIVE]], {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[THREE]], %[[ONE]], %[[EIGHT]], %[[ONE]], %[[FOUR]], %[[ONE]], %[[TWO]], %[[ZERO]], %[[ONE]], %[[ZERO]], %[[THREE]], %[[ONE]], %[[ONE]], %[[ZERO]], %[[ZERO]], %[[ONE]], {{[^,]+}})
func.func @ncw_static(%ctx: !hip.context, %x: memref<1x2x5xf32, 1>, %w: memref<2x3x4xf32, 1>, %y: memref<1x3x8xf32, 1>) {
  hip.conv_transpose(%ctx) ins(%x, %w : memref<1x2x5xf32, 1>, memref<2x3x4xf32, 1>)
      outs(%y : memref<1x3x8xf32, 1>)
      {kernel_shape = [4], strides = [2], pads = [1, 3], dilations = [1], output_padding = [0], group = 1}
  return
}

// CHECK-LABEL: llvm.func @ncw_dynamic
// CHECK-DAG: %[[ZERO:[a-zA-Z0-9_]+]] = llvm.mlir.constant(0 : i64)
// CHECK-DAG: %[[ONE:[a-zA-Z0-9_]+]] = llvm.mlir.constant(1 : i64)
// CHECK-DAG: %[[TWO:[a-zA-Z0-9_]+]] = llvm.mlir.constant(2 : i64)
// CHECK-DAG: %[[THREE:[a-zA-Z0-9_]+]] = llvm.mlir.constant(3 : i64)
// CHECK-DAG: %[[FOUR:[a-zA-Z0-9_]+]] = llvm.mlir.constant(4 : i64)
// CHECK-DAG: %[[IW:[a-zA-Z0-9_]+]] = llvm.extractvalue {{.*}}[3, 2]
// CHECK-DAG: %[[OW:[a-zA-Z0-9_]+]] = llvm.extractvalue {{.*}}[3, 2]
// CHECK: llvm.call @wrap_conv_transpose({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[ONE]], %[[TWO]], %[[ONE]], %[[IW]], {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[THREE]], %[[ONE]], %[[OW]], %[[ONE]], %[[FOUR]], %[[ONE]], %[[TWO]], %[[ZERO]], %[[ONE]], %[[ZERO]], %[[THREE]], %[[ONE]], %[[ONE]], %[[ZERO]], %[[ZERO]], %[[ONE]], {{[^,]+}})
func.func @ncw_dynamic(%ctx: !hip.context, %x: memref<1x2x?xf32, 1>, %w: memref<2x3x4xf32, 1>, %y: memref<1x3x?xf32, 1>) {
  hip.conv_transpose(%ctx) ins(%x, %w : memref<1x2x?xf32, 1>, memref<2x3x4xf32, 1>)
      outs(%y : memref<1x3x?xf32, 1>)
      {kernel_shape = [4], strides = [2], pads = [1, 3], dilations = [1], output_padding = [0], group = 1}
  return
}
