module {
  func.func @main(%input: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f32> {
    %dim = torch.constant.int -1
    %true = torch.constant.bool true
    %out = torch.aten._softmax %input, %dim, %true : !torch.vtensor<[2,3],f16>, !torch.int, !torch.bool -> !torch.vtensor<[2,3],f32>
    return %out : !torch.vtensor<[2,3],f32>
  }
}
