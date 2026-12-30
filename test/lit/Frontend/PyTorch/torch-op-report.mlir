// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The op report (HIPDNN_EP_DEBUG=1) of a Torch graph, and the full list of
// unsupported ops, of which the conversion's own error names only the first.

// RUN: split-file %s %t
// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %t/good.mlir --hip-add-context-arg --convert-torch-to-hip -o /dev/null 2>&1 | FileCheck %s --check-prefix=GOOD
// RUN: env HIPDNN_EP_DEBUG=1 not hip-mlir-opt %t/bad.mlir --hip-add-context-arg --convert-torch-to-hip -o /dev/null 2>&1 | FileCheck %s --check-prefix=BAD
// RUN: not hip-mlir-opt %t/bad.mlir --hip-add-context-arg --convert-torch-to-hip -o /dev/null 2>&1 | FileCheck %s --check-prefix=OFF
// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %t/list.mlir --hip-add-context-arg --convert-torch-to-hip -o /dev/null 2>&1 | FileCheck %s --check-prefix=LIST
// RUN: env HIPDNN_EP_DEBUG=1 not hip-mlir-opt %t/item.mlir --hip-add-context-arg --convert-torch-to-hip -o /dev/null 2>&1 | FileCheck %s --check-prefix=ITEM

// An op that returns a list of tensors counts; the unpacking of it does not.
// LIST:      [hip-ep report] PyTorch: 1 ops (1 types) -> 0 HIP ops
// LIST-NEXT: NO HIP OP: 1 of 1 ops
// LIST-NEXT: 1 split_with_sizes{{$}}
// LIST-NOT:  ListUnpack

// An op that returns no tensor is listed when it stops the compile.
// ITEM:      compile FAILED in convert-torch-to-hip
// ITEM-NEXT: UNSUPPORTED{{:}}
// ITEM:      1 item{{$}}

// Constants and lists are not ops of the model.
// GOOD:      [hip-ep report] PyTorch: 3 ops (2 types) -> 2 HIP ops
// GOOD-NEXT: ONE HIP OP: 2 of 3 ops
// GOOD-NEXT: 2 sigmoid -> sigmoid
// GOOD-NEXT: NO HIP OP: 1 of 3 ops
// GOOD-NEXT: 1 view{{$}}

// BAD:      failed to legalize operation 'torch.aten.expm1'
// BAD-NOT:  error:
// BAD:      [hip-ep report] PyTorch: 5 ops (3 types) -> compile FAILED in convert-torch-to-hip
// BAD-NEXT: UNSUPPORTED{{:}} 3 of 5 ops cannot be converted
// BAD-NEXT: 2 expm1{{$}}
// BAD-NEXT: 1 erfinv{{$}}
// BAD-NOT:  sigmoid

// OFF-NOT: hip-ep report

//--- good.mlir
module {
  func.func @main(%x: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[2,2],f32> {
    %two = torch.constant.int 2
    %sizes = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %0 = torch.aten.sigmoid %x : !torch.vtensor<[1,4],f32> -> !torch.vtensor<[1,4],f32>
    %1 = torch.aten.view %0, %sizes : !torch.vtensor<[1,4],f32>, !torch.list<int> -> !torch.vtensor<[2,2],f32>
    %2 = torch.aten.sigmoid %1 : !torch.vtensor<[2,2],f32> -> !torch.vtensor<[2,2],f32>
    return %2 : !torch.vtensor<[2,2],f32>
  }
}

//--- list.mlir
module {
  func.func @main(%x: !torch.vtensor<[1,6],f32>) -> !torch.vtensor<[1,3],f32> {
    %int1 = torch.constant.int 1
    %int3 = torch.constant.int 3
    %sizes = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
    %l = torch.aten.split_with_sizes %x, %sizes, %int1 : !torch.vtensor<[1,6],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor<[1,3],f32>>
    %p:2 = torch.prim.ListUnpack %l : !torch.list<vtensor<[1,3],f32>> -> !torch.vtensor<[1,3],f32>, !torch.vtensor<[1,3],f32>
    return %p#0 : !torch.vtensor<[1,3],f32>
  }
}

//--- item.mlir
module {
  func.func @main(%x: !torch.vtensor<[],f32>, %y: !torch.vtensor<[2],f32>) -> !torch.vtensor<[2],f32> {
    %v = torch.aten.item %x : !torch.vtensor<[],f32> -> !torch.float
    %r = torch.aten.mul.Scalar %y, %v : !torch.vtensor<[2],f32>, !torch.float -> !torch.vtensor<[2],f32>
    return %r : !torch.vtensor<[2],f32>
  }
}

//--- bad.mlir
module {
  func.func @main(%x: !torch.vtensor<[1,3],f32>) -> !torch.vtensor<[1,3],f32> {
    %0 = torch.aten.sigmoid %x : !torch.vtensor<[1,3],f32> -> !torch.vtensor<[1,3],f32>
    %1 = torch.aten.expm1 %0 : !torch.vtensor<[1,3],f32> -> !torch.vtensor<[1,3],f32>
    %2 = torch.aten.sigmoid %1 : !torch.vtensor<[1,3],f32> -> !torch.vtensor<[1,3],f32>
    %3 = torch.aten.expm1 %2 : !torch.vtensor<[1,3],f32> -> !torch.vtensor<[1,3],f32>
    %4 = torch.aten.erfinv %3 : !torch.vtensor<[1,3],f32> -> !torch.vtensor<[1,3],f32>
    return %4 : !torch.vtensor<[1,3],f32>
  }
}
