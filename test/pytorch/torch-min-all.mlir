module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[],f32> {
    %result = torch.aten.min %input : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[],f32>
    return %result : !torch.vtensor<[],f32>
  }
}
