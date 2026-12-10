// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// `--hip-resolve-if-result-dims` on a long shape-preserving branch: each
// elementwise op takes its size from an init sized by tensor.dim of the
// previous result. Those links are followed without spending the recursion
// budget, so the chain length does not limit resolution.

// RUN: hip-mlir-opt --hip-resolve-if-result-dims --cse %s | FileCheck %s

// CHECK-LABEL: func.func @long_chain(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x8xf32>)
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x8xf32>
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[N]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8xf32>
// CHECK-NOT: hip.if_result_dim

module {
  func.func @long_chain(%ctx: !hip.context, %c: i1, %x: tensor<?x8xf32>)
      -> tensor<?x8xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x8xf32>)
        then @chain_then else @chain_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8xf32>)
        captures(%x : tensor<?x8xf32>) -> (tensor<?x8xf32>)
        then @chain_then else @chain_else {num_outputs = 1 : i32}
    return %r : tensor<?x8xf32>
  }

  // 200 chained hip.neg ops.
  func.func private @chain_then(%ctx: !hip.context, %x: tensor<?x8xf32>)
      -> tensor<?x8xf32> {
    %c0 = arith.constant 0 : index
    %d0 = tensor.dim %x, %c0 : tensor<?x8xf32>
    %i0 = tensor.empty(%d0) : tensor<?x8xf32>
    %y0 = hip.neg(%ctx) ins(%x : tensor<?x8xf32>)
        outs(%i0 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d1 = tensor.dim %y0, %c0 : tensor<?x8xf32>
    %i1 = tensor.empty(%d1) : tensor<?x8xf32>
    %y1 = hip.neg(%ctx) ins(%y0 : tensor<?x8xf32>)
        outs(%i1 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d2 = tensor.dim %y1, %c0 : tensor<?x8xf32>
    %i2 = tensor.empty(%d2) : tensor<?x8xf32>
    %y2 = hip.neg(%ctx) ins(%y1 : tensor<?x8xf32>)
        outs(%i2 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d3 = tensor.dim %y2, %c0 : tensor<?x8xf32>
    %i3 = tensor.empty(%d3) : tensor<?x8xf32>
    %y3 = hip.neg(%ctx) ins(%y2 : tensor<?x8xf32>)
        outs(%i3 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d4 = tensor.dim %y3, %c0 : tensor<?x8xf32>
    %i4 = tensor.empty(%d4) : tensor<?x8xf32>
    %y4 = hip.neg(%ctx) ins(%y3 : tensor<?x8xf32>)
        outs(%i4 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d5 = tensor.dim %y4, %c0 : tensor<?x8xf32>
    %i5 = tensor.empty(%d5) : tensor<?x8xf32>
    %y5 = hip.neg(%ctx) ins(%y4 : tensor<?x8xf32>)
        outs(%i5 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d6 = tensor.dim %y5, %c0 : tensor<?x8xf32>
    %i6 = tensor.empty(%d6) : tensor<?x8xf32>
    %y6 = hip.neg(%ctx) ins(%y5 : tensor<?x8xf32>)
        outs(%i6 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d7 = tensor.dim %y6, %c0 : tensor<?x8xf32>
    %i7 = tensor.empty(%d7) : tensor<?x8xf32>
    %y7 = hip.neg(%ctx) ins(%y6 : tensor<?x8xf32>)
        outs(%i7 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d8 = tensor.dim %y7, %c0 : tensor<?x8xf32>
    %i8 = tensor.empty(%d8) : tensor<?x8xf32>
    %y8 = hip.neg(%ctx) ins(%y7 : tensor<?x8xf32>)
        outs(%i8 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d9 = tensor.dim %y8, %c0 : tensor<?x8xf32>
    %i9 = tensor.empty(%d9) : tensor<?x8xf32>
    %y9 = hip.neg(%ctx) ins(%y8 : tensor<?x8xf32>)
        outs(%i9 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d10 = tensor.dim %y9, %c0 : tensor<?x8xf32>
    %i10 = tensor.empty(%d10) : tensor<?x8xf32>
    %y10 = hip.neg(%ctx) ins(%y9 : tensor<?x8xf32>)
        outs(%i10 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d11 = tensor.dim %y10, %c0 : tensor<?x8xf32>
    %i11 = tensor.empty(%d11) : tensor<?x8xf32>
    %y11 = hip.neg(%ctx) ins(%y10 : tensor<?x8xf32>)
        outs(%i11 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d12 = tensor.dim %y11, %c0 : tensor<?x8xf32>
    %i12 = tensor.empty(%d12) : tensor<?x8xf32>
    %y12 = hip.neg(%ctx) ins(%y11 : tensor<?x8xf32>)
        outs(%i12 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d13 = tensor.dim %y12, %c0 : tensor<?x8xf32>
    %i13 = tensor.empty(%d13) : tensor<?x8xf32>
    %y13 = hip.neg(%ctx) ins(%y12 : tensor<?x8xf32>)
        outs(%i13 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d14 = tensor.dim %y13, %c0 : tensor<?x8xf32>
    %i14 = tensor.empty(%d14) : tensor<?x8xf32>
    %y14 = hip.neg(%ctx) ins(%y13 : tensor<?x8xf32>)
        outs(%i14 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d15 = tensor.dim %y14, %c0 : tensor<?x8xf32>
    %i15 = tensor.empty(%d15) : tensor<?x8xf32>
    %y15 = hip.neg(%ctx) ins(%y14 : tensor<?x8xf32>)
        outs(%i15 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d16 = tensor.dim %y15, %c0 : tensor<?x8xf32>
    %i16 = tensor.empty(%d16) : tensor<?x8xf32>
    %y16 = hip.neg(%ctx) ins(%y15 : tensor<?x8xf32>)
        outs(%i16 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d17 = tensor.dim %y16, %c0 : tensor<?x8xf32>
    %i17 = tensor.empty(%d17) : tensor<?x8xf32>
    %y17 = hip.neg(%ctx) ins(%y16 : tensor<?x8xf32>)
        outs(%i17 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d18 = tensor.dim %y17, %c0 : tensor<?x8xf32>
    %i18 = tensor.empty(%d18) : tensor<?x8xf32>
    %y18 = hip.neg(%ctx) ins(%y17 : tensor<?x8xf32>)
        outs(%i18 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d19 = tensor.dim %y18, %c0 : tensor<?x8xf32>
    %i19 = tensor.empty(%d19) : tensor<?x8xf32>
    %y19 = hip.neg(%ctx) ins(%y18 : tensor<?x8xf32>)
        outs(%i19 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d20 = tensor.dim %y19, %c0 : tensor<?x8xf32>
    %i20 = tensor.empty(%d20) : tensor<?x8xf32>
    %y20 = hip.neg(%ctx) ins(%y19 : tensor<?x8xf32>)
        outs(%i20 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d21 = tensor.dim %y20, %c0 : tensor<?x8xf32>
    %i21 = tensor.empty(%d21) : tensor<?x8xf32>
    %y21 = hip.neg(%ctx) ins(%y20 : tensor<?x8xf32>)
        outs(%i21 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d22 = tensor.dim %y21, %c0 : tensor<?x8xf32>
    %i22 = tensor.empty(%d22) : tensor<?x8xf32>
    %y22 = hip.neg(%ctx) ins(%y21 : tensor<?x8xf32>)
        outs(%i22 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d23 = tensor.dim %y22, %c0 : tensor<?x8xf32>
    %i23 = tensor.empty(%d23) : tensor<?x8xf32>
    %y23 = hip.neg(%ctx) ins(%y22 : tensor<?x8xf32>)
        outs(%i23 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d24 = tensor.dim %y23, %c0 : tensor<?x8xf32>
    %i24 = tensor.empty(%d24) : tensor<?x8xf32>
    %y24 = hip.neg(%ctx) ins(%y23 : tensor<?x8xf32>)
        outs(%i24 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d25 = tensor.dim %y24, %c0 : tensor<?x8xf32>
    %i25 = tensor.empty(%d25) : tensor<?x8xf32>
    %y25 = hip.neg(%ctx) ins(%y24 : tensor<?x8xf32>)
        outs(%i25 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d26 = tensor.dim %y25, %c0 : tensor<?x8xf32>
    %i26 = tensor.empty(%d26) : tensor<?x8xf32>
    %y26 = hip.neg(%ctx) ins(%y25 : tensor<?x8xf32>)
        outs(%i26 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d27 = tensor.dim %y26, %c0 : tensor<?x8xf32>
    %i27 = tensor.empty(%d27) : tensor<?x8xf32>
    %y27 = hip.neg(%ctx) ins(%y26 : tensor<?x8xf32>)
        outs(%i27 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d28 = tensor.dim %y27, %c0 : tensor<?x8xf32>
    %i28 = tensor.empty(%d28) : tensor<?x8xf32>
    %y28 = hip.neg(%ctx) ins(%y27 : tensor<?x8xf32>)
        outs(%i28 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d29 = tensor.dim %y28, %c0 : tensor<?x8xf32>
    %i29 = tensor.empty(%d29) : tensor<?x8xf32>
    %y29 = hip.neg(%ctx) ins(%y28 : tensor<?x8xf32>)
        outs(%i29 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d30 = tensor.dim %y29, %c0 : tensor<?x8xf32>
    %i30 = tensor.empty(%d30) : tensor<?x8xf32>
    %y30 = hip.neg(%ctx) ins(%y29 : tensor<?x8xf32>)
        outs(%i30 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d31 = tensor.dim %y30, %c0 : tensor<?x8xf32>
    %i31 = tensor.empty(%d31) : tensor<?x8xf32>
    %y31 = hip.neg(%ctx) ins(%y30 : tensor<?x8xf32>)
        outs(%i31 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d32 = tensor.dim %y31, %c0 : tensor<?x8xf32>
    %i32 = tensor.empty(%d32) : tensor<?x8xf32>
    %y32 = hip.neg(%ctx) ins(%y31 : tensor<?x8xf32>)
        outs(%i32 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d33 = tensor.dim %y32, %c0 : tensor<?x8xf32>
    %i33 = tensor.empty(%d33) : tensor<?x8xf32>
    %y33 = hip.neg(%ctx) ins(%y32 : tensor<?x8xf32>)
        outs(%i33 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d34 = tensor.dim %y33, %c0 : tensor<?x8xf32>
    %i34 = tensor.empty(%d34) : tensor<?x8xf32>
    %y34 = hip.neg(%ctx) ins(%y33 : tensor<?x8xf32>)
        outs(%i34 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d35 = tensor.dim %y34, %c0 : tensor<?x8xf32>
    %i35 = tensor.empty(%d35) : tensor<?x8xf32>
    %y35 = hip.neg(%ctx) ins(%y34 : tensor<?x8xf32>)
        outs(%i35 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d36 = tensor.dim %y35, %c0 : tensor<?x8xf32>
    %i36 = tensor.empty(%d36) : tensor<?x8xf32>
    %y36 = hip.neg(%ctx) ins(%y35 : tensor<?x8xf32>)
        outs(%i36 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d37 = tensor.dim %y36, %c0 : tensor<?x8xf32>
    %i37 = tensor.empty(%d37) : tensor<?x8xf32>
    %y37 = hip.neg(%ctx) ins(%y36 : tensor<?x8xf32>)
        outs(%i37 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d38 = tensor.dim %y37, %c0 : tensor<?x8xf32>
    %i38 = tensor.empty(%d38) : tensor<?x8xf32>
    %y38 = hip.neg(%ctx) ins(%y37 : tensor<?x8xf32>)
        outs(%i38 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d39 = tensor.dim %y38, %c0 : tensor<?x8xf32>
    %i39 = tensor.empty(%d39) : tensor<?x8xf32>
    %y39 = hip.neg(%ctx) ins(%y38 : tensor<?x8xf32>)
        outs(%i39 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d40 = tensor.dim %y39, %c0 : tensor<?x8xf32>
    %i40 = tensor.empty(%d40) : tensor<?x8xf32>
    %y40 = hip.neg(%ctx) ins(%y39 : tensor<?x8xf32>)
        outs(%i40 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d41 = tensor.dim %y40, %c0 : tensor<?x8xf32>
    %i41 = tensor.empty(%d41) : tensor<?x8xf32>
    %y41 = hip.neg(%ctx) ins(%y40 : tensor<?x8xf32>)
        outs(%i41 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d42 = tensor.dim %y41, %c0 : tensor<?x8xf32>
    %i42 = tensor.empty(%d42) : tensor<?x8xf32>
    %y42 = hip.neg(%ctx) ins(%y41 : tensor<?x8xf32>)
        outs(%i42 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d43 = tensor.dim %y42, %c0 : tensor<?x8xf32>
    %i43 = tensor.empty(%d43) : tensor<?x8xf32>
    %y43 = hip.neg(%ctx) ins(%y42 : tensor<?x8xf32>)
        outs(%i43 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d44 = tensor.dim %y43, %c0 : tensor<?x8xf32>
    %i44 = tensor.empty(%d44) : tensor<?x8xf32>
    %y44 = hip.neg(%ctx) ins(%y43 : tensor<?x8xf32>)
        outs(%i44 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d45 = tensor.dim %y44, %c0 : tensor<?x8xf32>
    %i45 = tensor.empty(%d45) : tensor<?x8xf32>
    %y45 = hip.neg(%ctx) ins(%y44 : tensor<?x8xf32>)
        outs(%i45 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d46 = tensor.dim %y45, %c0 : tensor<?x8xf32>
    %i46 = tensor.empty(%d46) : tensor<?x8xf32>
    %y46 = hip.neg(%ctx) ins(%y45 : tensor<?x8xf32>)
        outs(%i46 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d47 = tensor.dim %y46, %c0 : tensor<?x8xf32>
    %i47 = tensor.empty(%d47) : tensor<?x8xf32>
    %y47 = hip.neg(%ctx) ins(%y46 : tensor<?x8xf32>)
        outs(%i47 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d48 = tensor.dim %y47, %c0 : tensor<?x8xf32>
    %i48 = tensor.empty(%d48) : tensor<?x8xf32>
    %y48 = hip.neg(%ctx) ins(%y47 : tensor<?x8xf32>)
        outs(%i48 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d49 = tensor.dim %y48, %c0 : tensor<?x8xf32>
    %i49 = tensor.empty(%d49) : tensor<?x8xf32>
    %y49 = hip.neg(%ctx) ins(%y48 : tensor<?x8xf32>)
        outs(%i49 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d50 = tensor.dim %y49, %c0 : tensor<?x8xf32>
    %i50 = tensor.empty(%d50) : tensor<?x8xf32>
    %y50 = hip.neg(%ctx) ins(%y49 : tensor<?x8xf32>)
        outs(%i50 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d51 = tensor.dim %y50, %c0 : tensor<?x8xf32>
    %i51 = tensor.empty(%d51) : tensor<?x8xf32>
    %y51 = hip.neg(%ctx) ins(%y50 : tensor<?x8xf32>)
        outs(%i51 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d52 = tensor.dim %y51, %c0 : tensor<?x8xf32>
    %i52 = tensor.empty(%d52) : tensor<?x8xf32>
    %y52 = hip.neg(%ctx) ins(%y51 : tensor<?x8xf32>)
        outs(%i52 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d53 = tensor.dim %y52, %c0 : tensor<?x8xf32>
    %i53 = tensor.empty(%d53) : tensor<?x8xf32>
    %y53 = hip.neg(%ctx) ins(%y52 : tensor<?x8xf32>)
        outs(%i53 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d54 = tensor.dim %y53, %c0 : tensor<?x8xf32>
    %i54 = tensor.empty(%d54) : tensor<?x8xf32>
    %y54 = hip.neg(%ctx) ins(%y53 : tensor<?x8xf32>)
        outs(%i54 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d55 = tensor.dim %y54, %c0 : tensor<?x8xf32>
    %i55 = tensor.empty(%d55) : tensor<?x8xf32>
    %y55 = hip.neg(%ctx) ins(%y54 : tensor<?x8xf32>)
        outs(%i55 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d56 = tensor.dim %y55, %c0 : tensor<?x8xf32>
    %i56 = tensor.empty(%d56) : tensor<?x8xf32>
    %y56 = hip.neg(%ctx) ins(%y55 : tensor<?x8xf32>)
        outs(%i56 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d57 = tensor.dim %y56, %c0 : tensor<?x8xf32>
    %i57 = tensor.empty(%d57) : tensor<?x8xf32>
    %y57 = hip.neg(%ctx) ins(%y56 : tensor<?x8xf32>)
        outs(%i57 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d58 = tensor.dim %y57, %c0 : tensor<?x8xf32>
    %i58 = tensor.empty(%d58) : tensor<?x8xf32>
    %y58 = hip.neg(%ctx) ins(%y57 : tensor<?x8xf32>)
        outs(%i58 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d59 = tensor.dim %y58, %c0 : tensor<?x8xf32>
    %i59 = tensor.empty(%d59) : tensor<?x8xf32>
    %y59 = hip.neg(%ctx) ins(%y58 : tensor<?x8xf32>)
        outs(%i59 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d60 = tensor.dim %y59, %c0 : tensor<?x8xf32>
    %i60 = tensor.empty(%d60) : tensor<?x8xf32>
    %y60 = hip.neg(%ctx) ins(%y59 : tensor<?x8xf32>)
        outs(%i60 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d61 = tensor.dim %y60, %c0 : tensor<?x8xf32>
    %i61 = tensor.empty(%d61) : tensor<?x8xf32>
    %y61 = hip.neg(%ctx) ins(%y60 : tensor<?x8xf32>)
        outs(%i61 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d62 = tensor.dim %y61, %c0 : tensor<?x8xf32>
    %i62 = tensor.empty(%d62) : tensor<?x8xf32>
    %y62 = hip.neg(%ctx) ins(%y61 : tensor<?x8xf32>)
        outs(%i62 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d63 = tensor.dim %y62, %c0 : tensor<?x8xf32>
    %i63 = tensor.empty(%d63) : tensor<?x8xf32>
    %y63 = hip.neg(%ctx) ins(%y62 : tensor<?x8xf32>)
        outs(%i63 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d64 = tensor.dim %y63, %c0 : tensor<?x8xf32>
    %i64 = tensor.empty(%d64) : tensor<?x8xf32>
    %y64 = hip.neg(%ctx) ins(%y63 : tensor<?x8xf32>)
        outs(%i64 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d65 = tensor.dim %y64, %c0 : tensor<?x8xf32>
    %i65 = tensor.empty(%d65) : tensor<?x8xf32>
    %y65 = hip.neg(%ctx) ins(%y64 : tensor<?x8xf32>)
        outs(%i65 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d66 = tensor.dim %y65, %c0 : tensor<?x8xf32>
    %i66 = tensor.empty(%d66) : tensor<?x8xf32>
    %y66 = hip.neg(%ctx) ins(%y65 : tensor<?x8xf32>)
        outs(%i66 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d67 = tensor.dim %y66, %c0 : tensor<?x8xf32>
    %i67 = tensor.empty(%d67) : tensor<?x8xf32>
    %y67 = hip.neg(%ctx) ins(%y66 : tensor<?x8xf32>)
        outs(%i67 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d68 = tensor.dim %y67, %c0 : tensor<?x8xf32>
    %i68 = tensor.empty(%d68) : tensor<?x8xf32>
    %y68 = hip.neg(%ctx) ins(%y67 : tensor<?x8xf32>)
        outs(%i68 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d69 = tensor.dim %y68, %c0 : tensor<?x8xf32>
    %i69 = tensor.empty(%d69) : tensor<?x8xf32>
    %y69 = hip.neg(%ctx) ins(%y68 : tensor<?x8xf32>)
        outs(%i69 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d70 = tensor.dim %y69, %c0 : tensor<?x8xf32>
    %i70 = tensor.empty(%d70) : tensor<?x8xf32>
    %y70 = hip.neg(%ctx) ins(%y69 : tensor<?x8xf32>)
        outs(%i70 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d71 = tensor.dim %y70, %c0 : tensor<?x8xf32>
    %i71 = tensor.empty(%d71) : tensor<?x8xf32>
    %y71 = hip.neg(%ctx) ins(%y70 : tensor<?x8xf32>)
        outs(%i71 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d72 = tensor.dim %y71, %c0 : tensor<?x8xf32>
    %i72 = tensor.empty(%d72) : tensor<?x8xf32>
    %y72 = hip.neg(%ctx) ins(%y71 : tensor<?x8xf32>)
        outs(%i72 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d73 = tensor.dim %y72, %c0 : tensor<?x8xf32>
    %i73 = tensor.empty(%d73) : tensor<?x8xf32>
    %y73 = hip.neg(%ctx) ins(%y72 : tensor<?x8xf32>)
        outs(%i73 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d74 = tensor.dim %y73, %c0 : tensor<?x8xf32>
    %i74 = tensor.empty(%d74) : tensor<?x8xf32>
    %y74 = hip.neg(%ctx) ins(%y73 : tensor<?x8xf32>)
        outs(%i74 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d75 = tensor.dim %y74, %c0 : tensor<?x8xf32>
    %i75 = tensor.empty(%d75) : tensor<?x8xf32>
    %y75 = hip.neg(%ctx) ins(%y74 : tensor<?x8xf32>)
        outs(%i75 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d76 = tensor.dim %y75, %c0 : tensor<?x8xf32>
    %i76 = tensor.empty(%d76) : tensor<?x8xf32>
    %y76 = hip.neg(%ctx) ins(%y75 : tensor<?x8xf32>)
        outs(%i76 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d77 = tensor.dim %y76, %c0 : tensor<?x8xf32>
    %i77 = tensor.empty(%d77) : tensor<?x8xf32>
    %y77 = hip.neg(%ctx) ins(%y76 : tensor<?x8xf32>)
        outs(%i77 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d78 = tensor.dim %y77, %c0 : tensor<?x8xf32>
    %i78 = tensor.empty(%d78) : tensor<?x8xf32>
    %y78 = hip.neg(%ctx) ins(%y77 : tensor<?x8xf32>)
        outs(%i78 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d79 = tensor.dim %y78, %c0 : tensor<?x8xf32>
    %i79 = tensor.empty(%d79) : tensor<?x8xf32>
    %y79 = hip.neg(%ctx) ins(%y78 : tensor<?x8xf32>)
        outs(%i79 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d80 = tensor.dim %y79, %c0 : tensor<?x8xf32>
    %i80 = tensor.empty(%d80) : tensor<?x8xf32>
    %y80 = hip.neg(%ctx) ins(%y79 : tensor<?x8xf32>)
        outs(%i80 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d81 = tensor.dim %y80, %c0 : tensor<?x8xf32>
    %i81 = tensor.empty(%d81) : tensor<?x8xf32>
    %y81 = hip.neg(%ctx) ins(%y80 : tensor<?x8xf32>)
        outs(%i81 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d82 = tensor.dim %y81, %c0 : tensor<?x8xf32>
    %i82 = tensor.empty(%d82) : tensor<?x8xf32>
    %y82 = hip.neg(%ctx) ins(%y81 : tensor<?x8xf32>)
        outs(%i82 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d83 = tensor.dim %y82, %c0 : tensor<?x8xf32>
    %i83 = tensor.empty(%d83) : tensor<?x8xf32>
    %y83 = hip.neg(%ctx) ins(%y82 : tensor<?x8xf32>)
        outs(%i83 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d84 = tensor.dim %y83, %c0 : tensor<?x8xf32>
    %i84 = tensor.empty(%d84) : tensor<?x8xf32>
    %y84 = hip.neg(%ctx) ins(%y83 : tensor<?x8xf32>)
        outs(%i84 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d85 = tensor.dim %y84, %c0 : tensor<?x8xf32>
    %i85 = tensor.empty(%d85) : tensor<?x8xf32>
    %y85 = hip.neg(%ctx) ins(%y84 : tensor<?x8xf32>)
        outs(%i85 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d86 = tensor.dim %y85, %c0 : tensor<?x8xf32>
    %i86 = tensor.empty(%d86) : tensor<?x8xf32>
    %y86 = hip.neg(%ctx) ins(%y85 : tensor<?x8xf32>)
        outs(%i86 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d87 = tensor.dim %y86, %c0 : tensor<?x8xf32>
    %i87 = tensor.empty(%d87) : tensor<?x8xf32>
    %y87 = hip.neg(%ctx) ins(%y86 : tensor<?x8xf32>)
        outs(%i87 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d88 = tensor.dim %y87, %c0 : tensor<?x8xf32>
    %i88 = tensor.empty(%d88) : tensor<?x8xf32>
    %y88 = hip.neg(%ctx) ins(%y87 : tensor<?x8xf32>)
        outs(%i88 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d89 = tensor.dim %y88, %c0 : tensor<?x8xf32>
    %i89 = tensor.empty(%d89) : tensor<?x8xf32>
    %y89 = hip.neg(%ctx) ins(%y88 : tensor<?x8xf32>)
        outs(%i89 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d90 = tensor.dim %y89, %c0 : tensor<?x8xf32>
    %i90 = tensor.empty(%d90) : tensor<?x8xf32>
    %y90 = hip.neg(%ctx) ins(%y89 : tensor<?x8xf32>)
        outs(%i90 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d91 = tensor.dim %y90, %c0 : tensor<?x8xf32>
    %i91 = tensor.empty(%d91) : tensor<?x8xf32>
    %y91 = hip.neg(%ctx) ins(%y90 : tensor<?x8xf32>)
        outs(%i91 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d92 = tensor.dim %y91, %c0 : tensor<?x8xf32>
    %i92 = tensor.empty(%d92) : tensor<?x8xf32>
    %y92 = hip.neg(%ctx) ins(%y91 : tensor<?x8xf32>)
        outs(%i92 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d93 = tensor.dim %y92, %c0 : tensor<?x8xf32>
    %i93 = tensor.empty(%d93) : tensor<?x8xf32>
    %y93 = hip.neg(%ctx) ins(%y92 : tensor<?x8xf32>)
        outs(%i93 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d94 = tensor.dim %y93, %c0 : tensor<?x8xf32>
    %i94 = tensor.empty(%d94) : tensor<?x8xf32>
    %y94 = hip.neg(%ctx) ins(%y93 : tensor<?x8xf32>)
        outs(%i94 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d95 = tensor.dim %y94, %c0 : tensor<?x8xf32>
    %i95 = tensor.empty(%d95) : tensor<?x8xf32>
    %y95 = hip.neg(%ctx) ins(%y94 : tensor<?x8xf32>)
        outs(%i95 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d96 = tensor.dim %y95, %c0 : tensor<?x8xf32>
    %i96 = tensor.empty(%d96) : tensor<?x8xf32>
    %y96 = hip.neg(%ctx) ins(%y95 : tensor<?x8xf32>)
        outs(%i96 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d97 = tensor.dim %y96, %c0 : tensor<?x8xf32>
    %i97 = tensor.empty(%d97) : tensor<?x8xf32>
    %y97 = hip.neg(%ctx) ins(%y96 : tensor<?x8xf32>)
        outs(%i97 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d98 = tensor.dim %y97, %c0 : tensor<?x8xf32>
    %i98 = tensor.empty(%d98) : tensor<?x8xf32>
    %y98 = hip.neg(%ctx) ins(%y97 : tensor<?x8xf32>)
        outs(%i98 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d99 = tensor.dim %y98, %c0 : tensor<?x8xf32>
    %i99 = tensor.empty(%d99) : tensor<?x8xf32>
    %y99 = hip.neg(%ctx) ins(%y98 : tensor<?x8xf32>)
        outs(%i99 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d100 = tensor.dim %y99, %c0 : tensor<?x8xf32>
    %i100 = tensor.empty(%d100) : tensor<?x8xf32>
    %y100 = hip.neg(%ctx) ins(%y99 : tensor<?x8xf32>)
        outs(%i100 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d101 = tensor.dim %y100, %c0 : tensor<?x8xf32>
    %i101 = tensor.empty(%d101) : tensor<?x8xf32>
    %y101 = hip.neg(%ctx) ins(%y100 : tensor<?x8xf32>)
        outs(%i101 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d102 = tensor.dim %y101, %c0 : tensor<?x8xf32>
    %i102 = tensor.empty(%d102) : tensor<?x8xf32>
    %y102 = hip.neg(%ctx) ins(%y101 : tensor<?x8xf32>)
        outs(%i102 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d103 = tensor.dim %y102, %c0 : tensor<?x8xf32>
    %i103 = tensor.empty(%d103) : tensor<?x8xf32>
    %y103 = hip.neg(%ctx) ins(%y102 : tensor<?x8xf32>)
        outs(%i103 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d104 = tensor.dim %y103, %c0 : tensor<?x8xf32>
    %i104 = tensor.empty(%d104) : tensor<?x8xf32>
    %y104 = hip.neg(%ctx) ins(%y103 : tensor<?x8xf32>)
        outs(%i104 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d105 = tensor.dim %y104, %c0 : tensor<?x8xf32>
    %i105 = tensor.empty(%d105) : tensor<?x8xf32>
    %y105 = hip.neg(%ctx) ins(%y104 : tensor<?x8xf32>)
        outs(%i105 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d106 = tensor.dim %y105, %c0 : tensor<?x8xf32>
    %i106 = tensor.empty(%d106) : tensor<?x8xf32>
    %y106 = hip.neg(%ctx) ins(%y105 : tensor<?x8xf32>)
        outs(%i106 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d107 = tensor.dim %y106, %c0 : tensor<?x8xf32>
    %i107 = tensor.empty(%d107) : tensor<?x8xf32>
    %y107 = hip.neg(%ctx) ins(%y106 : tensor<?x8xf32>)
        outs(%i107 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d108 = tensor.dim %y107, %c0 : tensor<?x8xf32>
    %i108 = tensor.empty(%d108) : tensor<?x8xf32>
    %y108 = hip.neg(%ctx) ins(%y107 : tensor<?x8xf32>)
        outs(%i108 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d109 = tensor.dim %y108, %c0 : tensor<?x8xf32>
    %i109 = tensor.empty(%d109) : tensor<?x8xf32>
    %y109 = hip.neg(%ctx) ins(%y108 : tensor<?x8xf32>)
        outs(%i109 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d110 = tensor.dim %y109, %c0 : tensor<?x8xf32>
    %i110 = tensor.empty(%d110) : tensor<?x8xf32>
    %y110 = hip.neg(%ctx) ins(%y109 : tensor<?x8xf32>)
        outs(%i110 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d111 = tensor.dim %y110, %c0 : tensor<?x8xf32>
    %i111 = tensor.empty(%d111) : tensor<?x8xf32>
    %y111 = hip.neg(%ctx) ins(%y110 : tensor<?x8xf32>)
        outs(%i111 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d112 = tensor.dim %y111, %c0 : tensor<?x8xf32>
    %i112 = tensor.empty(%d112) : tensor<?x8xf32>
    %y112 = hip.neg(%ctx) ins(%y111 : tensor<?x8xf32>)
        outs(%i112 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d113 = tensor.dim %y112, %c0 : tensor<?x8xf32>
    %i113 = tensor.empty(%d113) : tensor<?x8xf32>
    %y113 = hip.neg(%ctx) ins(%y112 : tensor<?x8xf32>)
        outs(%i113 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d114 = tensor.dim %y113, %c0 : tensor<?x8xf32>
    %i114 = tensor.empty(%d114) : tensor<?x8xf32>
    %y114 = hip.neg(%ctx) ins(%y113 : tensor<?x8xf32>)
        outs(%i114 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d115 = tensor.dim %y114, %c0 : tensor<?x8xf32>
    %i115 = tensor.empty(%d115) : tensor<?x8xf32>
    %y115 = hip.neg(%ctx) ins(%y114 : tensor<?x8xf32>)
        outs(%i115 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d116 = tensor.dim %y115, %c0 : tensor<?x8xf32>
    %i116 = tensor.empty(%d116) : tensor<?x8xf32>
    %y116 = hip.neg(%ctx) ins(%y115 : tensor<?x8xf32>)
        outs(%i116 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d117 = tensor.dim %y116, %c0 : tensor<?x8xf32>
    %i117 = tensor.empty(%d117) : tensor<?x8xf32>
    %y117 = hip.neg(%ctx) ins(%y116 : tensor<?x8xf32>)
        outs(%i117 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d118 = tensor.dim %y117, %c0 : tensor<?x8xf32>
    %i118 = tensor.empty(%d118) : tensor<?x8xf32>
    %y118 = hip.neg(%ctx) ins(%y117 : tensor<?x8xf32>)
        outs(%i118 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d119 = tensor.dim %y118, %c0 : tensor<?x8xf32>
    %i119 = tensor.empty(%d119) : tensor<?x8xf32>
    %y119 = hip.neg(%ctx) ins(%y118 : tensor<?x8xf32>)
        outs(%i119 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d120 = tensor.dim %y119, %c0 : tensor<?x8xf32>
    %i120 = tensor.empty(%d120) : tensor<?x8xf32>
    %y120 = hip.neg(%ctx) ins(%y119 : tensor<?x8xf32>)
        outs(%i120 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d121 = tensor.dim %y120, %c0 : tensor<?x8xf32>
    %i121 = tensor.empty(%d121) : tensor<?x8xf32>
    %y121 = hip.neg(%ctx) ins(%y120 : tensor<?x8xf32>)
        outs(%i121 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d122 = tensor.dim %y121, %c0 : tensor<?x8xf32>
    %i122 = tensor.empty(%d122) : tensor<?x8xf32>
    %y122 = hip.neg(%ctx) ins(%y121 : tensor<?x8xf32>)
        outs(%i122 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d123 = tensor.dim %y122, %c0 : tensor<?x8xf32>
    %i123 = tensor.empty(%d123) : tensor<?x8xf32>
    %y123 = hip.neg(%ctx) ins(%y122 : tensor<?x8xf32>)
        outs(%i123 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d124 = tensor.dim %y123, %c0 : tensor<?x8xf32>
    %i124 = tensor.empty(%d124) : tensor<?x8xf32>
    %y124 = hip.neg(%ctx) ins(%y123 : tensor<?x8xf32>)
        outs(%i124 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d125 = tensor.dim %y124, %c0 : tensor<?x8xf32>
    %i125 = tensor.empty(%d125) : tensor<?x8xf32>
    %y125 = hip.neg(%ctx) ins(%y124 : tensor<?x8xf32>)
        outs(%i125 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d126 = tensor.dim %y125, %c0 : tensor<?x8xf32>
    %i126 = tensor.empty(%d126) : tensor<?x8xf32>
    %y126 = hip.neg(%ctx) ins(%y125 : tensor<?x8xf32>)
        outs(%i126 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d127 = tensor.dim %y126, %c0 : tensor<?x8xf32>
    %i127 = tensor.empty(%d127) : tensor<?x8xf32>
    %y127 = hip.neg(%ctx) ins(%y126 : tensor<?x8xf32>)
        outs(%i127 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d128 = tensor.dim %y127, %c0 : tensor<?x8xf32>
    %i128 = tensor.empty(%d128) : tensor<?x8xf32>
    %y128 = hip.neg(%ctx) ins(%y127 : tensor<?x8xf32>)
        outs(%i128 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d129 = tensor.dim %y128, %c0 : tensor<?x8xf32>
    %i129 = tensor.empty(%d129) : tensor<?x8xf32>
    %y129 = hip.neg(%ctx) ins(%y128 : tensor<?x8xf32>)
        outs(%i129 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d130 = tensor.dim %y129, %c0 : tensor<?x8xf32>
    %i130 = tensor.empty(%d130) : tensor<?x8xf32>
    %y130 = hip.neg(%ctx) ins(%y129 : tensor<?x8xf32>)
        outs(%i130 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d131 = tensor.dim %y130, %c0 : tensor<?x8xf32>
    %i131 = tensor.empty(%d131) : tensor<?x8xf32>
    %y131 = hip.neg(%ctx) ins(%y130 : tensor<?x8xf32>)
        outs(%i131 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d132 = tensor.dim %y131, %c0 : tensor<?x8xf32>
    %i132 = tensor.empty(%d132) : tensor<?x8xf32>
    %y132 = hip.neg(%ctx) ins(%y131 : tensor<?x8xf32>)
        outs(%i132 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d133 = tensor.dim %y132, %c0 : tensor<?x8xf32>
    %i133 = tensor.empty(%d133) : tensor<?x8xf32>
    %y133 = hip.neg(%ctx) ins(%y132 : tensor<?x8xf32>)
        outs(%i133 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d134 = tensor.dim %y133, %c0 : tensor<?x8xf32>
    %i134 = tensor.empty(%d134) : tensor<?x8xf32>
    %y134 = hip.neg(%ctx) ins(%y133 : tensor<?x8xf32>)
        outs(%i134 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d135 = tensor.dim %y134, %c0 : tensor<?x8xf32>
    %i135 = tensor.empty(%d135) : tensor<?x8xf32>
    %y135 = hip.neg(%ctx) ins(%y134 : tensor<?x8xf32>)
        outs(%i135 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d136 = tensor.dim %y135, %c0 : tensor<?x8xf32>
    %i136 = tensor.empty(%d136) : tensor<?x8xf32>
    %y136 = hip.neg(%ctx) ins(%y135 : tensor<?x8xf32>)
        outs(%i136 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d137 = tensor.dim %y136, %c0 : tensor<?x8xf32>
    %i137 = tensor.empty(%d137) : tensor<?x8xf32>
    %y137 = hip.neg(%ctx) ins(%y136 : tensor<?x8xf32>)
        outs(%i137 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d138 = tensor.dim %y137, %c0 : tensor<?x8xf32>
    %i138 = tensor.empty(%d138) : tensor<?x8xf32>
    %y138 = hip.neg(%ctx) ins(%y137 : tensor<?x8xf32>)
        outs(%i138 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d139 = tensor.dim %y138, %c0 : tensor<?x8xf32>
    %i139 = tensor.empty(%d139) : tensor<?x8xf32>
    %y139 = hip.neg(%ctx) ins(%y138 : tensor<?x8xf32>)
        outs(%i139 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d140 = tensor.dim %y139, %c0 : tensor<?x8xf32>
    %i140 = tensor.empty(%d140) : tensor<?x8xf32>
    %y140 = hip.neg(%ctx) ins(%y139 : tensor<?x8xf32>)
        outs(%i140 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d141 = tensor.dim %y140, %c0 : tensor<?x8xf32>
    %i141 = tensor.empty(%d141) : tensor<?x8xf32>
    %y141 = hip.neg(%ctx) ins(%y140 : tensor<?x8xf32>)
        outs(%i141 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d142 = tensor.dim %y141, %c0 : tensor<?x8xf32>
    %i142 = tensor.empty(%d142) : tensor<?x8xf32>
    %y142 = hip.neg(%ctx) ins(%y141 : tensor<?x8xf32>)
        outs(%i142 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d143 = tensor.dim %y142, %c0 : tensor<?x8xf32>
    %i143 = tensor.empty(%d143) : tensor<?x8xf32>
    %y143 = hip.neg(%ctx) ins(%y142 : tensor<?x8xf32>)
        outs(%i143 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d144 = tensor.dim %y143, %c0 : tensor<?x8xf32>
    %i144 = tensor.empty(%d144) : tensor<?x8xf32>
    %y144 = hip.neg(%ctx) ins(%y143 : tensor<?x8xf32>)
        outs(%i144 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d145 = tensor.dim %y144, %c0 : tensor<?x8xf32>
    %i145 = tensor.empty(%d145) : tensor<?x8xf32>
    %y145 = hip.neg(%ctx) ins(%y144 : tensor<?x8xf32>)
        outs(%i145 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d146 = tensor.dim %y145, %c0 : tensor<?x8xf32>
    %i146 = tensor.empty(%d146) : tensor<?x8xf32>
    %y146 = hip.neg(%ctx) ins(%y145 : tensor<?x8xf32>)
        outs(%i146 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d147 = tensor.dim %y146, %c0 : tensor<?x8xf32>
    %i147 = tensor.empty(%d147) : tensor<?x8xf32>
    %y147 = hip.neg(%ctx) ins(%y146 : tensor<?x8xf32>)
        outs(%i147 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d148 = tensor.dim %y147, %c0 : tensor<?x8xf32>
    %i148 = tensor.empty(%d148) : tensor<?x8xf32>
    %y148 = hip.neg(%ctx) ins(%y147 : tensor<?x8xf32>)
        outs(%i148 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d149 = tensor.dim %y148, %c0 : tensor<?x8xf32>
    %i149 = tensor.empty(%d149) : tensor<?x8xf32>
    %y149 = hip.neg(%ctx) ins(%y148 : tensor<?x8xf32>)
        outs(%i149 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d150 = tensor.dim %y149, %c0 : tensor<?x8xf32>
    %i150 = tensor.empty(%d150) : tensor<?x8xf32>
    %y150 = hip.neg(%ctx) ins(%y149 : tensor<?x8xf32>)
        outs(%i150 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d151 = tensor.dim %y150, %c0 : tensor<?x8xf32>
    %i151 = tensor.empty(%d151) : tensor<?x8xf32>
    %y151 = hip.neg(%ctx) ins(%y150 : tensor<?x8xf32>)
        outs(%i151 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d152 = tensor.dim %y151, %c0 : tensor<?x8xf32>
    %i152 = tensor.empty(%d152) : tensor<?x8xf32>
    %y152 = hip.neg(%ctx) ins(%y151 : tensor<?x8xf32>)
        outs(%i152 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d153 = tensor.dim %y152, %c0 : tensor<?x8xf32>
    %i153 = tensor.empty(%d153) : tensor<?x8xf32>
    %y153 = hip.neg(%ctx) ins(%y152 : tensor<?x8xf32>)
        outs(%i153 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d154 = tensor.dim %y153, %c0 : tensor<?x8xf32>
    %i154 = tensor.empty(%d154) : tensor<?x8xf32>
    %y154 = hip.neg(%ctx) ins(%y153 : tensor<?x8xf32>)
        outs(%i154 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d155 = tensor.dim %y154, %c0 : tensor<?x8xf32>
    %i155 = tensor.empty(%d155) : tensor<?x8xf32>
    %y155 = hip.neg(%ctx) ins(%y154 : tensor<?x8xf32>)
        outs(%i155 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d156 = tensor.dim %y155, %c0 : tensor<?x8xf32>
    %i156 = tensor.empty(%d156) : tensor<?x8xf32>
    %y156 = hip.neg(%ctx) ins(%y155 : tensor<?x8xf32>)
        outs(%i156 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d157 = tensor.dim %y156, %c0 : tensor<?x8xf32>
    %i157 = tensor.empty(%d157) : tensor<?x8xf32>
    %y157 = hip.neg(%ctx) ins(%y156 : tensor<?x8xf32>)
        outs(%i157 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d158 = tensor.dim %y157, %c0 : tensor<?x8xf32>
    %i158 = tensor.empty(%d158) : tensor<?x8xf32>
    %y158 = hip.neg(%ctx) ins(%y157 : tensor<?x8xf32>)
        outs(%i158 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d159 = tensor.dim %y158, %c0 : tensor<?x8xf32>
    %i159 = tensor.empty(%d159) : tensor<?x8xf32>
    %y159 = hip.neg(%ctx) ins(%y158 : tensor<?x8xf32>)
        outs(%i159 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d160 = tensor.dim %y159, %c0 : tensor<?x8xf32>
    %i160 = tensor.empty(%d160) : tensor<?x8xf32>
    %y160 = hip.neg(%ctx) ins(%y159 : tensor<?x8xf32>)
        outs(%i160 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d161 = tensor.dim %y160, %c0 : tensor<?x8xf32>
    %i161 = tensor.empty(%d161) : tensor<?x8xf32>
    %y161 = hip.neg(%ctx) ins(%y160 : tensor<?x8xf32>)
        outs(%i161 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d162 = tensor.dim %y161, %c0 : tensor<?x8xf32>
    %i162 = tensor.empty(%d162) : tensor<?x8xf32>
    %y162 = hip.neg(%ctx) ins(%y161 : tensor<?x8xf32>)
        outs(%i162 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d163 = tensor.dim %y162, %c0 : tensor<?x8xf32>
    %i163 = tensor.empty(%d163) : tensor<?x8xf32>
    %y163 = hip.neg(%ctx) ins(%y162 : tensor<?x8xf32>)
        outs(%i163 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d164 = tensor.dim %y163, %c0 : tensor<?x8xf32>
    %i164 = tensor.empty(%d164) : tensor<?x8xf32>
    %y164 = hip.neg(%ctx) ins(%y163 : tensor<?x8xf32>)
        outs(%i164 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d165 = tensor.dim %y164, %c0 : tensor<?x8xf32>
    %i165 = tensor.empty(%d165) : tensor<?x8xf32>
    %y165 = hip.neg(%ctx) ins(%y164 : tensor<?x8xf32>)
        outs(%i165 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d166 = tensor.dim %y165, %c0 : tensor<?x8xf32>
    %i166 = tensor.empty(%d166) : tensor<?x8xf32>
    %y166 = hip.neg(%ctx) ins(%y165 : tensor<?x8xf32>)
        outs(%i166 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d167 = tensor.dim %y166, %c0 : tensor<?x8xf32>
    %i167 = tensor.empty(%d167) : tensor<?x8xf32>
    %y167 = hip.neg(%ctx) ins(%y166 : tensor<?x8xf32>)
        outs(%i167 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d168 = tensor.dim %y167, %c0 : tensor<?x8xf32>
    %i168 = tensor.empty(%d168) : tensor<?x8xf32>
    %y168 = hip.neg(%ctx) ins(%y167 : tensor<?x8xf32>)
        outs(%i168 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d169 = tensor.dim %y168, %c0 : tensor<?x8xf32>
    %i169 = tensor.empty(%d169) : tensor<?x8xf32>
    %y169 = hip.neg(%ctx) ins(%y168 : tensor<?x8xf32>)
        outs(%i169 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d170 = tensor.dim %y169, %c0 : tensor<?x8xf32>
    %i170 = tensor.empty(%d170) : tensor<?x8xf32>
    %y170 = hip.neg(%ctx) ins(%y169 : tensor<?x8xf32>)
        outs(%i170 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d171 = tensor.dim %y170, %c0 : tensor<?x8xf32>
    %i171 = tensor.empty(%d171) : tensor<?x8xf32>
    %y171 = hip.neg(%ctx) ins(%y170 : tensor<?x8xf32>)
        outs(%i171 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d172 = tensor.dim %y171, %c0 : tensor<?x8xf32>
    %i172 = tensor.empty(%d172) : tensor<?x8xf32>
    %y172 = hip.neg(%ctx) ins(%y171 : tensor<?x8xf32>)
        outs(%i172 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d173 = tensor.dim %y172, %c0 : tensor<?x8xf32>
    %i173 = tensor.empty(%d173) : tensor<?x8xf32>
    %y173 = hip.neg(%ctx) ins(%y172 : tensor<?x8xf32>)
        outs(%i173 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d174 = tensor.dim %y173, %c0 : tensor<?x8xf32>
    %i174 = tensor.empty(%d174) : tensor<?x8xf32>
    %y174 = hip.neg(%ctx) ins(%y173 : tensor<?x8xf32>)
        outs(%i174 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d175 = tensor.dim %y174, %c0 : tensor<?x8xf32>
    %i175 = tensor.empty(%d175) : tensor<?x8xf32>
    %y175 = hip.neg(%ctx) ins(%y174 : tensor<?x8xf32>)
        outs(%i175 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d176 = tensor.dim %y175, %c0 : tensor<?x8xf32>
    %i176 = tensor.empty(%d176) : tensor<?x8xf32>
    %y176 = hip.neg(%ctx) ins(%y175 : tensor<?x8xf32>)
        outs(%i176 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d177 = tensor.dim %y176, %c0 : tensor<?x8xf32>
    %i177 = tensor.empty(%d177) : tensor<?x8xf32>
    %y177 = hip.neg(%ctx) ins(%y176 : tensor<?x8xf32>)
        outs(%i177 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d178 = tensor.dim %y177, %c0 : tensor<?x8xf32>
    %i178 = tensor.empty(%d178) : tensor<?x8xf32>
    %y178 = hip.neg(%ctx) ins(%y177 : tensor<?x8xf32>)
        outs(%i178 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d179 = tensor.dim %y178, %c0 : tensor<?x8xf32>
    %i179 = tensor.empty(%d179) : tensor<?x8xf32>
    %y179 = hip.neg(%ctx) ins(%y178 : tensor<?x8xf32>)
        outs(%i179 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d180 = tensor.dim %y179, %c0 : tensor<?x8xf32>
    %i180 = tensor.empty(%d180) : tensor<?x8xf32>
    %y180 = hip.neg(%ctx) ins(%y179 : tensor<?x8xf32>)
        outs(%i180 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d181 = tensor.dim %y180, %c0 : tensor<?x8xf32>
    %i181 = tensor.empty(%d181) : tensor<?x8xf32>
    %y181 = hip.neg(%ctx) ins(%y180 : tensor<?x8xf32>)
        outs(%i181 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d182 = tensor.dim %y181, %c0 : tensor<?x8xf32>
    %i182 = tensor.empty(%d182) : tensor<?x8xf32>
    %y182 = hip.neg(%ctx) ins(%y181 : tensor<?x8xf32>)
        outs(%i182 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d183 = tensor.dim %y182, %c0 : tensor<?x8xf32>
    %i183 = tensor.empty(%d183) : tensor<?x8xf32>
    %y183 = hip.neg(%ctx) ins(%y182 : tensor<?x8xf32>)
        outs(%i183 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d184 = tensor.dim %y183, %c0 : tensor<?x8xf32>
    %i184 = tensor.empty(%d184) : tensor<?x8xf32>
    %y184 = hip.neg(%ctx) ins(%y183 : tensor<?x8xf32>)
        outs(%i184 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d185 = tensor.dim %y184, %c0 : tensor<?x8xf32>
    %i185 = tensor.empty(%d185) : tensor<?x8xf32>
    %y185 = hip.neg(%ctx) ins(%y184 : tensor<?x8xf32>)
        outs(%i185 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d186 = tensor.dim %y185, %c0 : tensor<?x8xf32>
    %i186 = tensor.empty(%d186) : tensor<?x8xf32>
    %y186 = hip.neg(%ctx) ins(%y185 : tensor<?x8xf32>)
        outs(%i186 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d187 = tensor.dim %y186, %c0 : tensor<?x8xf32>
    %i187 = tensor.empty(%d187) : tensor<?x8xf32>
    %y187 = hip.neg(%ctx) ins(%y186 : tensor<?x8xf32>)
        outs(%i187 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d188 = tensor.dim %y187, %c0 : tensor<?x8xf32>
    %i188 = tensor.empty(%d188) : tensor<?x8xf32>
    %y188 = hip.neg(%ctx) ins(%y187 : tensor<?x8xf32>)
        outs(%i188 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d189 = tensor.dim %y188, %c0 : tensor<?x8xf32>
    %i189 = tensor.empty(%d189) : tensor<?x8xf32>
    %y189 = hip.neg(%ctx) ins(%y188 : tensor<?x8xf32>)
        outs(%i189 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d190 = tensor.dim %y189, %c0 : tensor<?x8xf32>
    %i190 = tensor.empty(%d190) : tensor<?x8xf32>
    %y190 = hip.neg(%ctx) ins(%y189 : tensor<?x8xf32>)
        outs(%i190 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d191 = tensor.dim %y190, %c0 : tensor<?x8xf32>
    %i191 = tensor.empty(%d191) : tensor<?x8xf32>
    %y191 = hip.neg(%ctx) ins(%y190 : tensor<?x8xf32>)
        outs(%i191 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d192 = tensor.dim %y191, %c0 : tensor<?x8xf32>
    %i192 = tensor.empty(%d192) : tensor<?x8xf32>
    %y192 = hip.neg(%ctx) ins(%y191 : tensor<?x8xf32>)
        outs(%i192 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d193 = tensor.dim %y192, %c0 : tensor<?x8xf32>
    %i193 = tensor.empty(%d193) : tensor<?x8xf32>
    %y193 = hip.neg(%ctx) ins(%y192 : tensor<?x8xf32>)
        outs(%i193 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d194 = tensor.dim %y193, %c0 : tensor<?x8xf32>
    %i194 = tensor.empty(%d194) : tensor<?x8xf32>
    %y194 = hip.neg(%ctx) ins(%y193 : tensor<?x8xf32>)
        outs(%i194 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d195 = tensor.dim %y194, %c0 : tensor<?x8xf32>
    %i195 = tensor.empty(%d195) : tensor<?x8xf32>
    %y195 = hip.neg(%ctx) ins(%y194 : tensor<?x8xf32>)
        outs(%i195 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d196 = tensor.dim %y195, %c0 : tensor<?x8xf32>
    %i196 = tensor.empty(%d196) : tensor<?x8xf32>
    %y196 = hip.neg(%ctx) ins(%y195 : tensor<?x8xf32>)
        outs(%i196 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d197 = tensor.dim %y196, %c0 : tensor<?x8xf32>
    %i197 = tensor.empty(%d197) : tensor<?x8xf32>
    %y197 = hip.neg(%ctx) ins(%y196 : tensor<?x8xf32>)
        outs(%i197 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d198 = tensor.dim %y197, %c0 : tensor<?x8xf32>
    %i198 = tensor.empty(%d198) : tensor<?x8xf32>
    %y198 = hip.neg(%ctx) ins(%y197 : tensor<?x8xf32>)
        outs(%i198 : tensor<?x8xf32>) : tensor<?x8xf32>
    %d199 = tensor.dim %y198, %c0 : tensor<?x8xf32>
    %i199 = tensor.empty(%d199) : tensor<?x8xf32>
    %y199 = hip.neg(%ctx) ins(%y198 : tensor<?x8xf32>)
        outs(%i199 : tensor<?x8xf32>) : tensor<?x8xf32>
    return %y199 : tensor<?x8xf32>
  }

  func.func private @chain_else(%ctx: !hip.context, %x: tensor<?x8xf32>)
      -> tensor<?x8xf32> {
    return %x : tensor<?x8xf32>
  }
}
