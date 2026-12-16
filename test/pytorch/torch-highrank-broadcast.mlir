module {
  func.func @main(%a: !torch.vtensor<[2,1,2,1,2],f32>, %b: !torch.vtensor<[1,2,1,2,1],f32>) -> !torch.vtensor<[2,2,2,2,2],f32> {
    %one = torch.constant.int 1
    %out = torch.aten.add.Tensor %a, %b, %one : !torch.vtensor<[2,1,2,1,2],f32>, !torch.vtensor<[1,2,1,2,1],f32>, !torch.int -> !torch.vtensor<[2,2,2,2,2],f32>
    return %out : !torch.vtensor<[2,2,2,2,2],f32>
  }
}
