module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>, %weight: !torch.vtensor<[3],f32>) -> !torch.vtensor<[2,3],f32> {
    %three = torch.constant.int 3
    %shape = torch.prim.ListConstruct %three : (!torch.int) -> !torch.list<int>
    %eps = torch.constant.float 1.000000e-05
    %out = torch.aten.rms_norm %input, %shape, %weight, %eps : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.vtensor<[3],f32>, !torch.float -> !torch.vtensor<[2,3],f32>
    return %out : !torch.vtensor<[2,3],f32>
  }
}
