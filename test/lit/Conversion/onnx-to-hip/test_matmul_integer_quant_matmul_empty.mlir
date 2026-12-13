// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip=conv-integer-quant-conv --split-input-file %s | FileCheck %s

// A zero extent gives zero-sized tensors that the TOSA lowering of
// hip.quant_matmul cannot represent, so each case stays on hip.matmul. Each
// case is its own @main_graph because hip.quant_matmul is outlined only from
// its entry block.

// An empty M.
module {
  func.func @main_graph(%a: tensor<0x8xi8>, %b: tensor<8x6xi8>,
                        %azp: tensor<i8>) -> tensor<0x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b, %azp)
        : (tensor<0x8xi8>, tensor<8x6xi8>, tensor<i8>) -> tensor<0x6xi32>
    return %y : tensor<0x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.quant_matmul
// CHECK: hip.matmul
// CHECK-SAME: tensor<0x8xf32>
// CHECK-NOT: hip.quant_matmul

// -----

// An empty batch on A.
module {
  func.func @main_graph(%a: tensor<0x4x8xui8>, %b: tensor<8x6xi8>)
      -> tensor<0x4x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b)
        : (tensor<0x4x8xui8>, tensor<8x6xi8>) -> tensor<0x4x6xi32>
    return %y : tensor<0x4x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.quant_matmul
// CHECK: hip.matmul
// CHECK-NOT: hip.quant_matmul

// -----

// An empty contraction dimension: the result is all zeros.
module {
  func.func @main_graph(%a: tensor<4x0xi8>, %b: tensor<0x6xi8>)
      -> tensor<4x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b)
        : (tensor<4x0xi8>, tensor<0x6xi8>) -> tensor<4x6xi32>
    return %y : tensor<4x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.quant_matmul
// CHECK: hip.matmul
// CHECK-NOT: hip.quant_matmul
