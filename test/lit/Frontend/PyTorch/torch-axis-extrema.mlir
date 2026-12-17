module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>) {
    %one = torch.constant.int 1
    %false = torch.constant.bool false
    %axes = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %max = torch.aten.amax %input, %axes, %false : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[2],f32>
    %min = torch.aten.amin %input, %axes, %false : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[2],f32>
    return %max, %min : !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
  }
}
