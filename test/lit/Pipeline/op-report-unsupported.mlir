// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A failed compile reports too, with every op that has no conversion. The
// compile's own error names only the first.

// RUN: env HIPDNN_EP_DEBUG=1 not hip-mlir-opt %s --onnx-to-hip-pipeline -o /dev/null 2>&1 | FileCheck %s
// RUN: env HIPDNN_EP_DEBUG=1 not hip-compiler %s -o %t.bc 2>&1 | FileCheck %s
// RUN: not hip-compiler %s -o %t.bc 2>&1 | FileCheck %s --check-prefix=OFF

// OFF-NOT: hip-ep report

// CHECK:      [hip-ep report] ONNX: 4 ops (3 types) -> compile FAILED in one-shot-bufferize
// CHECK-NEXT: UNSUPPORTED{{:}} 3 of 4 ops cannot be converted
// CHECK-NEXT: 2 Det2{{$}}
// CHECK-NEXT: 1 com.example.Op{{$}}
// CHECK-NEXT: ONE HIP OP: 1 of 4 ops
// CHECK-NEXT: 1 Relu -> max

module {
  func.func @main_graph(%x: tensor<2x4xf32> {onnx.name = "x"})
      -> (tensor<2x4xf32> {onnx.name = "y"}) {
    %0 = "onnx.Relu"(%x) : (tensor<2x4xf32>) -> tensor<2x4xf32>
    %1 = "onnx.Det2"(%0) : (tensor<2x4xf32>) -> tensor<2x4xf32>
    %2 = "onnx.Custom"(%1) {domain_name = "com.example", function_name = "com.example.Op"} : (tensor<2x4xf32>) -> tensor<2x4xf32>
    %3 = "onnx.Det2"(%2) : (tensor<2x4xf32>) -> tensor<2x4xf32>
    return %3 : tensor<2x4xf32>
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}
