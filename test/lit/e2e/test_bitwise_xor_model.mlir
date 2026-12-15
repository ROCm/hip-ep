// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s --check-prefix=HIP
// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s --check-prefix=LLVM

// HIP: hip.bitwise_xor
// HIP-SAME: tensor<?x?x1xi64>, tensor<1x1x8xi64>
// HIP-SAME: tensor<?x?x8xi64>
// HIP-NOT: onnx.BitwiseXor

// The last two arguments select INT64 and BITWISE_XOR, respectively.
// LLVM: llvm.call @hipdnn_ep_alloc_output(
// LLVM: [[DT:%[0-9]+]] = llvm.mlir.constant(4 : i64) : i64
// LLVM-NEXT: [[OP:%[0-9]+]] = llvm.mlir.constant(4 : i64) : i64
// LLVM-NEXT: llvm.call @wrap_elementwise({{.*}}, [[DT]], [[OP]])
// LLVM: llvm.func @inference_compute

module {
  func.func @main_graph(%a: tensor<?x?x1xi64> {onnx.name = "a"},
                        %b: tensor<1x1x8xi64> {onnx.name = "b"})
      -> (tensor<?x?x8xi64> {onnx.name = "output"}) {
    %0 = "onnx.BitwiseXor"(%a, %b) : (tensor<?x?x1xi64>, tensor<1x1x8xi64>) -> tensor<?x?x8xi64>
    "onnx.Return"(%0) : (tensor<?x?x8xi64>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}
