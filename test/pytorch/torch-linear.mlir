module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>, %weight: !torch.vtensor<[4,3],f32>, %bias: !torch.vtensor<[4],f32>) -> !torch.vtensor<[2,4],f32> {
    %result = torch.aten.linear %input, %weight, %bias : !torch.vtensor<[2,3],f32>, !torch.vtensor<[4,3],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[2,4],f32>
    return %result : !torch.vtensor<[2,4],f32>
  }
}
