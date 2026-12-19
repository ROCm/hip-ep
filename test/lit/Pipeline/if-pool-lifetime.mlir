// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: not hip-mlir-opt %s --onnx-to-hip-pipeline='resolve-pool-domain-conflicts=false' --hip-verify-pool-domains 2>&1 | FileCheck %s --check-prefix=LOCAL
// RUN: hip-mlir-opt %s --onnx-to-hip-pipeline='resolve-pool-domain-conflicts=true' --hip-verify-pool-domains | FileCheck %s
// RUN: hip-mlir-opt %s --hipdnn-pipeline='resolve-pool-domain-conflicts=true' --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=ORDER

// LOCAL: live caller pool domain 0 may be acquired by @main_graph_if_then
// ORDER: hip-pool-allocs
// ORDER: hip-resolve-pool-domain-conflicts
// ORDER: hip-collect-pool-metadata

// The Relu result is captured and read again after the If. Its 256 bytes
// and the If output occupy the caller's D0. Both arms can share D1.
// CHECK: module attributes {{.*}}hipdnn.pool_size = 512 : i64
// CHECK-LABEL: func.func @main_graph(
// CHECK: %[[BASE:.*]] = hip.get_pool({{.*}}) : memref<?xi8>
// CHECK: %[[A:.*]] = memref.view %[[BASE]][
// CHECK: hip.if({{.*}}) outs({{.*}}) captures(%[[A]] :
// CHECK: hip.add({{.*}}) ins({{.*}}, %[[A]] :
// CHECK-LABEL: func.func private @main_graph_if_then
// CHECK: hip.get_pool({{.*}}) {domain_id = 1 : i64}
// CHECK: hip.neg
// CHECK-LABEL: func.func private @main_graph_if_else
// CHECK: hip.get_pool({{.*}}) {domain_id = 1 : i64}
// CHECK: hip.abs
module {
  func.func @main_graph(%cond: tensor<i1> {onnx.name = "cond"},
                        %x: tensor<64xf32> {onnx.name = "x"})
      -> (tensor<64xf32> {onnx.name = "output"}) {
    %a = "onnx.Relu"(%x) : (tensor<64xf32>) -> tensor<64xf32>
    %res = "onnx.If"(%cond) ({
      %b = "onnx.Neg"(%a) : (tensor<64xf32>) -> tensor<64xf32>
      %c = "onnx.Add"(%b, %a) : (tensor<64xf32>, tensor<64xf32>) -> tensor<64xf32>
      "onnx.Yield"(%c) : (tensor<64xf32>) -> ()
    }, {
      %d = "onnx.Abs"(%a) : (tensor<64xf32>) -> tensor<64xf32>
      %e = "onnx.Mul"(%d, %a) : (tensor<64xf32>, tensor<64xf32>) -> tensor<64xf32>
      "onnx.Yield"(%e) : (tensor<64xf32>) -> ()
    }) : (tensor<i1>) -> tensor<64xf32>
    %r = "onnx.Add"(%res, %a) : (tensor<64xf32>, tensor<64xf32>) -> tensor<64xf32>
    "onnx.Return"(%r) : (tensor<64xf32>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}
