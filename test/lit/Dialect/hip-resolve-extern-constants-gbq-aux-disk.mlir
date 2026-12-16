// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt --hip-resolve-extern-constants %t/valid.mlir | FileCheck %s
// RUN: not hip-mlir-opt --hip-resolve-extern-constants %t/invalid.mlir 2>&1 | FileCheck %s --check-prefix=ERR

// CHECK-LABEL: func.func @gbq
// CHECK: %[[DATA:.*]] = hip.get_constant({{.*}}) {hip.disk_resident} : memref<16x2xui8>
// CHECK: %[[SCALES:.*]] = hip.get_constant({{.*}}) {hip.disk_resident} : memref<16x1xf16>
// CHECK: %[[ZP:.*]] = hip.get_constant({{.*}}) {hip.disk_resident} : memref<16x1xui8>
// CHECK: hip.gather_block_quantized({{.*}}) ins(%[[DATA]], {{.*}}, %[[SCALES]]
// CHECK-SAME: zero_points(%[[ZP]] : memref<16x1xui8>)

// ERR: disk-resident constant has no GPU copy; only axis-0 Gather data or GBQ data/scales/zero_points associated with disk-resident GBQ data may use it

//--- valid.mlir
module {
  memref.global "private" @data : memref<16x2xui8> alignment = 64 {
    hip.external_data = {disk_resident, index = 0 : i64, offset = 0 : i64, size = 32 : i64}
  }
  memref.global "private" @scales : memref<16x1xf16> alignment = 64 {
    hip.external_data = {disk_resident, index = 1 : i64, offset = 0 : i64, size = 32 : i64}
  }
  memref.global "private" @zp : memref<16x1xui8> alignment = 64 {
    hip.external_data = {disk_resident, index = 2 : i64, offset = 0 : i64, size = 16 : i64}
  }
  func.func @gbq(%ctx: !hip.context, %indices: memref<2xi64, 1>,
                 %out: memref<2x4xf16, 1>) {
    %data = memref.get_global @data : memref<16x2xui8>
    %scales = memref.get_global @scales : memref<16x1xf16>
    %zero_points = memref.get_global @zp : memref<16x1xui8>
    hip.gather_block_quantized(%ctx)
        ins(%data, %indices, %scales :
            memref<16x2xui8>, memref<2xi64, 1>, memref<16x1xf16>)
        zero_points(%zero_points : memref<16x1xui8>)
        outs(%out : memref<2x4xf16, 1>)
        {bits = 4 : i64, block_size = 4 : i64, gather_axis = 0 : i64,
         quantize_axis = 1 : i64}
    return
  }
}

//--- invalid.mlir
module {
  memref.global "private" @data : memref<16x2xui8> alignment = 64 {
    hip.external_data = {index = 0 : i64, offset = 0 : i64, size = 32 : i64}
  }
  memref.global "private" @scales : memref<16x1xf16> alignment = 64 {
    hip.external_data = {disk_resident, index = 1 : i64, offset = 0 : i64, size = 32 : i64}
  }
  func.func @gbq_invalid(%ctx: !hip.context, %indices: memref<2xi64, 1>,
                         %out: memref<2x4xf16, 1>) {
    %data = memref.get_global @data : memref<16x2xui8>
    %scales = memref.get_global @scales : memref<16x1xf16>
    hip.gather_block_quantized(%ctx)
        ins(%data, %indices, %scales :
            memref<16x2xui8>, memref<2xi64, 1>, memref<16x1xf16>)
        outs(%out : memref<2x4xf16, 1>)
        {bits = 4 : i64, block_size = 4 : i64, gather_axis = 0 : i64,
         quantize_axis = 1 : i64}
    return
  }
}
