module {
  func.func @main(%input: !torch.vtensor<[1,4,2,2],f32>, %weight: !torch.vtensor<[4],f32>, %bias: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,4,2,2],f32> {
    %groups = torch.constant.int 2
    %eps = torch.constant.float 1.000000e-05
    %true = torch.constant.bool true
    %out = torch.aten.group_norm %input, %groups, %weight, %bias, %eps, %true : !torch.vtensor<[1,4,2,2],f32>, !torch.int, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.float, !torch.bool -> !torch.vtensor<[1,4,2,2],f32>
    return %out : !torch.vtensor<[1,4,2,2],f32>
  }
}
