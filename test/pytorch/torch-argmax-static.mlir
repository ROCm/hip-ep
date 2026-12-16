module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2],si64> {
    %axis = torch.constant.int -1
    %keep = torch.constant.bool false
    %out = torch.aten.argmax %input, %axis, %keep : !torch.vtensor<[2,3],f32>, !torch.int, !torch.bool -> !torch.vtensor<[2],si64>
    return %out : !torch.vtensor<[2],si64>
  }
}
