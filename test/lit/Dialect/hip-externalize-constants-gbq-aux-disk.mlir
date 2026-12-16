// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' %s | FileCheck %s

// The large packed data table and its row-aligned scales/zero points all stay
// file-backed. The auxiliary tensors inherit residency from their GBQ data.
// CHECK: hipdnn.constant_source_kinds = array<i32: 4, 4, 4>
// CHECK-DAG: memref.global "private" @hip_ext_constant_engram_q4_data_0 {{.*}}hip.external_data = {disk_resident, index = 0 : i64
// CHECK-DAG: memref.global "private" @hip_ext_constant_engram_q4_scales_1 {{.*}}hip.external_data = {disk_resident, index = 1 : i64
// CHECK-DAG: memref.global "private" @hip_ext_constant_engram_q4_zp_2 {{.*}}hip.external_data = {disk_resident, index = 2 : i64
module {
  func.func @engram_gbq(%ctx: !hip.context, %indices: tensor<2xi64>,
                        %out: tensor<2x32xf16>) -> tensor<2x32xf16> {
    %data = hip.constant {
      location = "/weights/model.onnx.data", offset = 0 : i64,
      size = 25600000000 : i64, symbol_name_hint = "engram_q4_data"
    } : tensor<1600000000x16xui8>
    %scales = hip.constant {
      location = "/weights/model.onnx.data", offset = 25600000000 : i64,
      size = 6400000000 : i64, symbol_name_hint = "engram_q4_scales"
    } : tensor<1600000000x2xf16>
    %zero_points = hip.constant {
      location = "/weights/model.onnx.data", offset = 32000000000 : i64,
      size = 1600000000 : i64, symbol_name_hint = "engram_q4_zp"
    } : tensor<1600000000x1xui8>
    %result = hip.gather_block_quantized(%ctx)
        ins(%data, %indices, %scales :
            tensor<1600000000x16xui8>, tensor<2xi64>,
            tensor<1600000000x2xf16>)
        zero_points(%zero_points : tensor<1600000000x1xui8>)
        outs(%out : tensor<2x32xf16>)
        {bits = 4 : i64, block_size = 16 : i64, gather_axis = 0 : i64,
         quantize_axis = 1 : i64} : tensor<2x32xf16>
    return %result : tensor<2x32xf16>
  }
}
