module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>) {
    %axis = torch.constant.int 1
    %false = torch.constant.bool false
    %value, %index = torch.aten.min.dim %input, %axis, %false : !torch.vtensor<[2,3],f32>, !torch.int, !torch.bool -> !torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>
    return %value, %index : !torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>
  }
}
