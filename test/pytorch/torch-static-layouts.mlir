// Static slices with an omitted end, including Torch-MLIR's partial shape.
module {
  func.func @main(%input: !torch.vtensor<[2,4],f32>) -> !torch.vtensor<[2,4],f32> {
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %minus_two = torch.constant.int -2
    %none = torch.constant.none
    %fill = torch.constant.float -2.000000e+00
    %prefix = torch.aten.slice.Tensor %input, %one, %zero, %two, %one : !torch.vtensor<[2,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,2],f32>
    %suffix = torch.aten.slice.Tensor %input, %one, %minus_two, %none, %one : !torch.vtensor<[2,4],f32>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[2,?],f32>
    %parts = torch.prim.ListConstruct %suffix, %prefix : (!torch.vtensor<[2,?],f32>, !torch.vtensor<[2,2],f32>) -> !torch.list<vtensor<[2,?],f32>>
    %cat = torch.aten.cat %parts, %one : !torch.list<vtensor<[2,?],f32>>, !torch.int -> !torch.vtensor<[2,4],f32>
    %row = torch.aten.select.int %cat, %zero, %zero : !torch.vtensor<[2,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
    %paddings = torch.prim.ListConstruct %one, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %pad = torch.aten.constant_pad_nd %row, %paddings, %fill : !torch.vtensor<[4],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[7],f32>
    %leading = torch.aten.unsqueeze %pad, %zero : !torch.vtensor<[7],f32>, !torch.int -> !torch.vtensor<[1,7],f32>
    %squeezed = torch.aten.squeeze.dim %leading, %zero : !torch.vtensor<[1,7],f32>, !torch.int -> !torch.vtensor<[7],f32>
    %seven = torch.constant.int 7
    %dims = torch.prim.ListConstruct %two, %seven : (!torch.int, !torch.int) -> !torch.list<int>
    %broadcast = torch.aten.broadcast_to %squeezed, %dims : !torch.vtensor<[7],f32>, !torch.list<int> -> !torch.vtensor<[2,7],f32>
    %three = torch.constant.int 3
    %suffix_patch = torch.aten.slice.Tensor %broadcast, %one, %one, %three, %one : !torch.vtensor<[2,7],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,2],f32>
    %updated = torch.aten.slice_scatter %cat, %suffix_patch, %one, %minus_two, %none, %one : !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,2],f32>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[2,4],f32>
    return %updated : !torch.vtensor<[2,4],f32>
  }
}
