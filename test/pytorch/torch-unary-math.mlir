module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %abs = torch.aten.abs %input : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %sqrt = torch.aten.sqrt %abs : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %erf = torch.aten.erf %sqrt : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %tanh = torch.aten.tanh %erf : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %result = torch.aten.neg %tanh : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    return %result : !torch.vtensor<[2,3],f32>
  }
}
