module {
  func.func @main(%input: !torch.vtensor<[2,3],bf16>) -> !torch.vtensor<[2,3],f32> {
    %dim = torch.constant.int -1
    %float = torch.constant.int 6
    %out = torch.aten.softmax.int %input, %dim, %float : !torch.vtensor<[2,3],bf16>, !torch.int, !torch.int -> !torch.vtensor<[2,3],f32>
    return %out : !torch.vtensor<[2,3],f32>
  }
}
