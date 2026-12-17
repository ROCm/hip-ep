module {
  func.func @main(%input: !torch.vtensor<[2,257],f32>) -> (!torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>) {
    %k = torch.constant.int 257
    %axis = torch.constant.int -1
    %largest = torch.constant.bool true
    %sorted = torch.constant.bool true
    %values, %indices = torch.aten.topk %input, %k, %axis, %largest, %sorted : !torch.vtensor<[2,257],f32>, !torch.int, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>
    return %values, %indices : !torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>
  }
}
